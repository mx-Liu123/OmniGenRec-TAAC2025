import json
import pickle
import struct
from pathlib import Path
import sys
import numpy as np
import torch
from tqdm import tqdm
import os #miaoxin added
# yuyu added start
from concurrent.futures import ProcessPoolExecutor
try:
    import orjson as fastjson
except Exception:
    import json as fastjson

def _build_idx_one_json(args):
    sid, path = args
    pairs = []  # (cid, sid, off)
    with open(path, 'r', encoding='utf-8', buffering=1024*1024) as f:
        while True:
            off = f.tell()
            line = f.readline()
            if not line: break
            try:
                obj = fastjson.loads(line)
                cid = obj.get("anonymous_cid", obj.get("cid"))
                if cid is None: continue
                # 容错成 int
                if isinstance(cid, str):
                    cid = int(float(cid))
                elif isinstance(cid, float):
                    cid = int(cid)
                else:
                    cid = int(cid)
                pairs.append((cid, sid, off))
            except Exception:
                continue
    return np.array(pairs, dtype=[('cid','<u8'),('sid','<u4'),('off','<u8')])

def build_global_index(base_dir: Path, cache_dir: Path, fid: str):
    files = sorted(base_dir.glob("*.json"))
    if not files: return None
    out = cache_dir / f"emb_{fid}.idx.npy"
    if out.exists():  # 复用
        print(f"{fid} index exists")
        return np.load(out, mmap_mode='r')
    with ProcessPoolExecutor(max_workers=max(2, os.cpu_count()//2)) as ex:
        parts = list(ex.map(_build_idx_one_json, [(i, str(p)) for i,p in enumerate(files)]))
    idx = np.concatenate(parts) if parts else np.empty((0,), dtype=[('cid','<u8'),('sid','<u4'),('off','<u8')])
    idx.sort(order='cid')
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, idx)  # 小文件，后续可 mmap
    return np.load(out, mmap_mode='r')

def _parse_json_file(path):
    out = {}
    with open(path, 'r', encoding='utf-8', buffering=1024*1024) as f:
        for line in f:
            if not line:
                continue
            obj = fastjson.loads(line)
            cid = int(obj.get("anonymous_cid"))
            emb = obj.get("emb")
            if cid is not None and emb is not None:
                out[cid] = np.asarray(emb, dtype=np.float32)
    return out

def load_mm_emb_fast(mm_dir: Path, feat_id: str, dim: int):
    # if feat_id == '81':
    #     print("81 has been loaded")
    #     with open(mm_dir / f"emb_{feat_id}_{dim}.pkl", 'rb', buffering=1024*1024) as f:
    #         return pickle.load(f)
    base = mm_dir / f"emb_{feat_id}_{dim}"
    files = sorted(base.glob("*.json"))
    out = {}
    if not files:
        return out
    with ProcessPoolExecutor(max_workers=max(os.cpu_count() // 2, 2)) as ex:
        for part in ex.map(_parse_json_file, files, chunksize=1):
            out.update(part)
    return out
# yuyu added end
# yuyu added start
from functools import lru_cache

def _to_int_cid(x):
    if x is None:
        return None
    if isinstance(x, (int,)):
        return int(x)
    if isinstance(x, float):
        return int(x)
    if isinstance(x, str):
        s = x.strip().strip('"').strip()
        # 纯数字
        if s.isdigit():
            return int(s)
        try:
            return int(float(s))
        except Exception:
            return None
    return None

class JsonShardStore:
    def __init__(self, base_dir: Path, cache_dir: Path, fid: str):
        self.files = sorted(base_dir.glob("*.json"))
        # 大缓冲区减少 syscall
        self.fhs = [open(p, 'r', encoding='utf-8', buffering=1024*1024) for p in self.files]
        print('start to construct index')
        # gidx sorted by cid
        self.gidx = build_global_index(base_dir, cache_dir, fid)  # dtype=[('cid','<u8'),('sid','<u4'),('off','<u8')]

    def _loc(self, cid: int):
        a = self.gidx['cid']
        pos = np.searchsorted(a, cid)
        if pos < a.size and a[pos] == cid:
            return int(self.gidx['sid'][pos]), int(self.gidx['off'][pos])
        return None

    def _loc_many(self, ids: np.ndarray):
        """
        向量化定位一批 cid -> (hit_mask, sids, offs)
        - ids: np.int64 shape [N]
        - 返回:
            hit:  bool [N]
            sids: int64 [N] 命中则为 shard id，否则为 -1
            offs: int64 [N] 命中则为偏移，否则为 -1
        """
        ids = np.asarray(ids, dtype=np.int64)
        a = self.gidx['cid']  # sorted
        pos = np.searchsorted(a, ids)
        hit = (pos < a.size) & (a[pos] == ids)

        sids = np.full(ids.shape[0], -1, dtype=np.int64)
        offs = np.full(ids.shape[0], -1, dtype=np.int64)
        if np.any(hit):
            sids[hit] = self.gidx['sid'][pos[hit]].astype(np.int64)
            offs[hit] = self.gidx['off'][pos[hit]].astype(np.int64)
        return hit, sids, offs

    @lru_cache(maxsize=200000)
    def get(self, cid: int):
        loc = self._loc(cid)
        if loc is None:
            return None
        sid, off = loc
        fh = self.fhs[sid]
        fh.seek(off)
        line = fh.readline()
        obj = fastjson.loads(line)
        emb = obj.get("emb")
        if emb is None:
            return None
        return np.asarray(emb, dtype=np.float32)

    def get_many(self, ids: np.ndarray) -> dict[int, np.ndarray]:
        """
        批量读取：返回 {cid: vec}。按 shard 分组，一次打开（已在 __init__ 打开），顺序 seek 读取。
        """
        ids = np.asarray(ids, dtype=np.int64)
        out: dict[int, np.ndarray] = {}

        if ids.size == 0:
            return out

        hit, sids, offs = self._loc_many(ids)

        # 按 shard 分组（只保留命中的）
        # groups[sid] = list of (off, idx_in_ids)
        groups: dict[int, list[tuple[int, int]]] = {}
        idxs = np.nonzero(hit)[0]
        for i in idxs:
            sid = int(sids[i])
            off = int(offs[i])
            groups.setdefault(sid, []).append((off, i))

        # 逐个 shard 处理，按 off 排序以减少磁盘跳跃
        for sid, items in groups.items():
            items.sort(key=lambda x: x[0])  # 按 off 升序
            fh = self.fhs[sid]
            for off, i in items:
                fh.seek(off)
                line = fh.readline()
                obj = fastjson.loads(line)
                emb = obj.get("emb")
                if emb is not None:
                    out[int(ids[i])] = np.asarray(emb, dtype=np.float32)

        return out
# yuyu added end

# miaoxin added start
def validate_local_data(data_dir):
    """Validate if all required data files exist in local environment"""
    required_files = [
        'indexer.pkl',
        'item_feat_dict.json', 
        'seq.jsonl',
        'seq_offsets.pkl'
    ]
    
    data_path = Path(data_dir)
    missing_files = []
    
    for file_name in required_files:
        if not (data_path / file_name).exists():
            missing_files.append(file_name)
    
    if missing_files:
        print(f"⚠️  Warning: Missing required files: {missing_files}")
        return False
    
    # Check creative_emb directory
    creative_emb_path = data_path / 'creative_emb'
    if not creative_emb_path.exists():
        print("⚠️  Warning: creative_emb directory not found")
        return False
    
    print("✅ Local data validation passed")
    return True
# miaoxin added end
# miaoxin added start
def get_local_dataset_info(data_dir):
    """Get information about local dataset for debugging"""
    data_path = Path(data_dir)
    info = {
        'base_files': [],
        'creative_emb_dirs': [],
        'total_size_mb': 0
    }
    
    # Check base files
    base_files = ['indexer.pkl', 'item_feat_dict.json', 'seq.jsonl', 'seq_offsets.pkl']
    for file_name in base_files:
        file_path = data_path / file_name
        if file_path.exists():
            size_mb = file_path.stat().st_size / (1024 * 1024)
            info['base_files'].append(f"{file_name} ({size_mb:.2f} MB)")
            info['total_size_mb'] += size_mb
        else:
            info['base_files'].append(f"{file_name} (MISSING)")
    
    # Check creative_emb directories
    creative_emb_path = data_path / 'creative_emb'
    if creative_emb_path.exists():
        for emb_dir in creative_emb_path.iterdir():
            if emb_dir.is_dir():
                file_count = len(list(emb_dir.glob('*')))
                dir_size_mb = sum(f.stat().st_size for f in emb_dir.glob('*') if f.is_file()) / (1024 * 1024)
                info['creative_emb_dirs'].append(f"{emb_dir.name} ({file_count} files, {dir_size_mb:.2f} MB)")
                info['total_size_mb'] += dir_size_mb
    
    return info

def print_local_dataset_info(data_dir):
    """Print local dataset information"""
    info = get_local_dataset_info(data_dir)
    
    print("📊 LOCAL DATASET INFO:")
    print("📁 Base files:")
    for file_info in info['base_files']:
        print(f"   {file_info}")
    
    print("🎨 Creative embedding directories:")
    for dir_info in info['creative_emb_dirs']:
        print(f"   {dir_info}")
    
    print(f"💾 Total dataset size: {info['total_size_mb']:.2f} MB")
# miaoxin added end

class MyDataset(torch.utils.data.Dataset):
    """
    用户序列数据集

    Args:
        data_dir: 数据文件目录
        args: 全局参数

    Attributes:
        data_dir: 数据文件目录
        maxlen: 最大长度
        item_feat_dict: 物品特征字典
        mm_emb_ids: 激活的mm_emb特征ID
        mm_emb_dict: 多模态特征字典
        itemnum: 物品数量
        usernum: 用户数量
        indexer_i_rev: 物品索引字典 (reid -> item_id)
        indexer_u_rev: 用户索引字典 (reid -> user_id)
        indexer: 索引字典
        feature_default_value: 特征缺省值
        feature_types: 特征类型，分为user和item的sparse, array, emb, continual类型
        feat_statistics: 特征统计信息，包括user和item的特征数量
    """
    # yuyu added start
    def __init__(self, data_dir, args):
        """
        初始化数据集
        """
        super().__init__()
        print("🔍 Starting init MyDataset")
        self.data_dir = Path(data_dir)
        self._load_data_and_offsets()
        self.maxlen = args.maxlen
        self.mm_emb_ids = args.mm_emb_id
        self.item_feat_dict = json.load(open(Path(data_dir, "item_feat_dict.json"), 'r'))

        # ------------------------------
        # 多模态/嵌入：81（全量载入，可向量化） + 82+（惰性分片）
        # ------------------------------
        self.mm_emb_dict = {}
        self.json_stores = {}
        self._lookup = {}  # <-- 新增：feat_id -> {sorted_keys, emb_matrix, default_vec}（仅对可全量载入的）
        self._default_vec = {}  # <-- 新增：feat_id -> default 向量（对所有 fid 均可用）
        mm_dir = Path(data_dir, "creative_emb")
        EMB_SHAPE_DICT = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}

        for fid in self.mm_emb_ids:
            dim = EMB_SHAPE_DICT[fid]
            if fid == '81':
                # 81：一次性读取 + 向量化查表结构
                id2vec = load_mm_emb_fast(mm_dir, '81', dim)  # {item_id: np.ndarray(dim,)}
                self.mm_emb_dict['81'] = id2vec

                # 构建向量化查表：排序后的 keys + 堆叠矩阵
                # 注：若键是字符串，请先映射为 int；否则用 object 会变慢
                keys = np.fromiter(id2vec.keys(), dtype=np.int64)
                order = np.argsort(keys)
                sorted_keys = keys[order]
                emb_matrix = np.stack([id2vec[int(k)] for k in sorted_keys], axis=0).astype(np.float32)
                default_vec = np.zeros((dim,), dtype=np.float32)

                self._lookup['81'] = {
                    "sorted_keys": sorted_keys,  # [K]
                    "emb_matrix": emb_matrix,  # [K, dim]
                    "default_vec": default_vec,  # [dim]
                }
                self._default_vec['81'] = default_vec
            else:
                # 82+：惰性分片，准备批量读取接口
                base = mm_dir / f"emb_{fid}_{dim}"
                cache_dir = Path(os.environ.get("USER_CACHE_PATH", str(Path(data_dir, "_idx_cache"))))
                if base.exists():
                    self.json_stores[fid] = JsonShardStore(base, cache_dir, fid)
                # 默认向量（缺失/未命中用）
                self._default_vec[fid] = np.zeros((dim,), dtype=np.float32)

        # indexer
        with open(self.data_dir / 'indexer.pkl', 'rb') as ff:
            indexer = pickle.load(ff)
            self.itemnum = len(indexer['i'])
            self.usernum = len(indexer['u'])
        self.indexer_i_rev = {v: k for k, v in indexer['i'].items()}
        self.indexer_u_rev = {v: k for k, v in indexer['u'].items()}
        self.indexer = indexer

        self.feature_default_value, self.feature_types, self.feat_statistics = self._init_feat_info()
    # yuyu added end
    def _load_data_and_offsets(self):
        # 不在主进程里打开文件；只保存路径与偏移表
        self._data_path = self.data_dir / "seq.jsonl"
        self._data_file = None  # 每个 worker 进程懒打开
        with open(Path(self.data_dir, 'seq_offsets.pkl'), 'rb') as f:
            self.seq_offsets = pickle.load(f)
    
    def _ensure_worker_file(self):
        # 在 worker 进程里第一次调用时打开，之后复用
        if self._data_file is None:
            # 二进制读，独立文件句柄（每个进程一份）
            self._data_file = open(self._data_path, 'rb')
    
    def _load_user_data(self, uid):
        """
        从数据文件中加载单个用户的数据（worker 进程内各自使用自己的文件句柄）
        """
        self._ensure_worker_file()
        f = self._data_file
        f.seek(self.seq_offsets[uid])
        line = f.readline()           # bytes
        return json.loads(line)       # json.loads 支持 bytes，按 UTF-8 解
        
    @staticmethod
    def _pack_feature_batch(feat_batch_list):
        """
        将原始的 list[batch]，每个元素是长度为 L 的 list[dict]，打包为:
            packed[k] = torch.Tensor on CPU
        其中：
            - 稀疏/连续标量特征: int64, [B, L]
            - 数组特征:       int64, [B, L, max_array_len]
            - 多模态嵌入:     float32,[B, L, emb_dim]
        返回:
            packed: Dict[str, torch.Tensor]
        说明:
            这里通过首个样本首步的值类型来区分是 sparse / array / emb
            （因为 fill_missing_feat 已经补全了所有特征键）
        """
        assert len(feat_batch_list) > 0
        B = len(feat_batch_list)
        L = len(feat_batch_list[0])  # 你的 __getitem__ 已固定为 maxlen+1

        # 收集全部特征ID
        any_step_dict = feat_batch_list[0][0]
        feat_ids = list(any_step_dict.keys())

        packed = {}

        # 先判断每个特征的类型，再做一次性打包
        for k in feat_ids:
            # 取一个样本的一步，判断类型
            sample_val = feat_batch_list[0][0][k]

            # 1) 多模态 emb: numpy.ndarray / list[float]
            if isinstance(sample_val, np.ndarray) or (
                isinstance(sample_val, list) and len(sample_val) > 0 and isinstance(sample_val[0], (float, np.floating))
            ):
                # emb 特征
                # 需要 emb_dim
                # 从样本里找一个非空的
                emb_dim = None
                for i in range(B):
                    for j in range(L):
                        v = feat_batch_list[i][j][k]
                        if isinstance(v, np.ndarray):
                            emb_dim = v.shape[0]
                            break
                        if isinstance(v, list) and len(v) > 0 and isinstance(v[0], (float, np.floating)):
                            emb_dim = len(v)
                            break
                    if emb_dim is not None:
                        break
                if emb_dim is None:
                    # 全部为空，就从默认值里取（已是 np.zeros）
                    default_v = feat_batch_list[0][0][k]
                    emb_dim = len(default_v) if isinstance(default_v, list) else default_v.shape[0]

                arr = np.zeros((B, L, emb_dim), dtype=np.float32)
                for i in range(B):
                    for j in range(L):
                        v = feat_batch_list[i][j][k]
                        if isinstance(v, list):
                            v = np.array(v, dtype=np.float32)
                        if isinstance(v, np.ndarray) and v.size > 0:
                            arr[i, j, : min(emb_dim, v.shape[0])] = v[:emb_dim]
                packed[k] = torch.from_numpy(arr)  # CPU float32

            # 2) 数组特征: list[int]
            elif isinstance(sample_val, list):
                # 需要求出该特征在本 batch 内的最大 array_len
                max_array_len = 1
                for i in range(B):
                    for j in range(L):
                        v = feat_batch_list[i][j][k]
                        if isinstance(v, list):
                            max_array_len = max(max_array_len, len(v))

                arr = np.zeros((B, L, max_array_len), dtype=np.int64)
                for i in range(B):
                    for j in range(L):
                        v = feat_batch_list[i][j][k]
                        if isinstance(v, list) and len(v) > 0:
                            use_len = min(max_array_len, len(v))
                            arr[i, j, :use_len] = np.asarray(v[:use_len], dtype=np.int64)
                packed[k] = torch.from_numpy(arr)  # CPU int64

            else:
                # 3) 稀疏/标量（int）
                arr = np.zeros((B, L), dtype=np.int64)
                for i in range(B):
                    for j in range(L):
                        v = feat_batch_list[i][j][k]
                        # 有些场景会是 np.int64 / python int
                        arr[i, j] = int(v) if v is not None else 0
                packed[k] = torch.from_numpy(arr)  # CPU int64

        return packed
        


    def _random_neq(self, l, r, s):
        """
        生成一个不在序列s中的随机整数, 用于训练时的负采样

        Args:
            l: 随机整数的最小值
            r: 随机整数的最大值
            s: 序列

        Returns:
            t: 不在序列s中的随机整数
        """
        t = np.random.randint(l, r)
        while t in s or str(t) not in self.item_feat_dict:
            t = np.random.randint(l, r)
        return t

    def __getitem__(self, uid):
        """
        获取单个用户的数据，并进行padding处理，生成模型需要的数据格式
        """
        user_sequence = self._load_user_data(uid)  # [(u,i,user_feat,item_feat,action_type, _), ...]
        if not user_sequence:
            # 空用户：直接返回全 padding
            Z = self.maxlen + 1
            zeros_i32 = np.zeros([Z], dtype=np.int32)
            obj_arr = np.empty([Z], dtype=object)
            obj_arr[:] = self.feature_default_value
            return zeros_i32, zeros_i32, zeros_i32, zeros_i32, zeros_i32, zeros_i32, obj_arr, obj_arr, obj_arr

        # 1) 扩展成 interleave 序列（保持与你原始逻辑一致）
        ext = []
        for (u, i, user_feat, item_feat, action_type, _) in user_sequence:
            if u and user_feat:
                ext.insert(0, (u, user_feat, 2, action_type))  # user token 放前
            if i and item_feat:
                ext.append((i, item_feat, 1, action_type))  # item token 放后
        if len(ext) < 2:
            # 不足以形成 (seq,next) 配对，走全 padding
            Z = self.maxlen + 1
            zeros_i32 = np.zeros([Z], dtype=np.int32)
            obj_arr = np.empty([Z], dtype=object)
            obj_arr[:] = self.feature_default_value
            return zeros_i32, zeros_i32, zeros_i32, zeros_i32, zeros_i32, zeros_i32, obj_arr, obj_arr, obj_arr

        # 2) 右对齐到 maxlen+1：取末尾 K 个（K ≤ maxlen+1）
        seq_part = ext[:-1]
        nxt_part = ext[1:]
        L_full = len(seq_part)
        K = min(L_full, self.maxlen + 1)

        seq_tail = seq_part[-K:]  # list of tuples
        nxt_tail = nxt_part[-K:]

        # 切出各字段（向量化/数组化）
        seq_ids = np.asarray([t[0] for t in seq_tail], dtype=np.int64)  # [K]
        seq_types = np.asarray([t[2] for t in seq_tail], dtype=np.int32)  # [K]
        next_ids = np.asarray([t[0] for t in nxt_tail], dtype=np.int64)  # [K]
        next_types = np.asarray([t[2] for t in nxt_tail], dtype=np.int32)  # [K]
        next_act_array = np.asarray([0 if (t[3] is None) else int(t[3]) for t in nxt_tail], dtype=np.int32)

        seq_feats_raw = [t[1] for t in seq_tail]  # list[dict or None], len K
        pos_feats_raw = [t[1] for t in nxt_tail]  # list[dict or None], len K

        # 3) 需要写入到右对齐的位置范围
        Z = self.maxlen + 1
        pad_len = Z - K
        sl = slice(pad_len, Z)  # 右端区间

        # 4) 初始化承载数组
        seq = np.zeros([Z], dtype=np.int32)
        pos = np.zeros([Z], dtype=np.int32)
        neg = np.zeros([Z], dtype=np.int32)
        token_type = np.zeros([Z], dtype=np.int32)
        next_token_tp = np.zeros([Z], dtype=np.int32)
        next_action_tp = np.zeros([Z], dtype=np.int32)

        seq_feat = np.empty([Z], dtype=object)
        pos_feat = np.empty([Z], dtype=object)
        neg_feat = np.empty([Z], dtype=object)

        # 5) 写入 seq / token_type / next_token_type / next_action_type（右对齐）
        seq[sl] = seq_ids.astype(np.int32)
        token_type[sl] = seq_types
        next_token_tp[sl] = next_types
        next_action_tp[sl] = next_act_array

        # 6) 批量补全 seq_feat 与 pos_feat
        #    这里 ids 用 seq_ids / next_ids；batch 内一次性把 81/82... 写回字典
        seq_feat_filled = self.batch_fill_missing_feat(seq_feats_raw, seq_ids)
        pos_feat_filled = self.batch_fill_missing_feat(pos_feats_raw, next_ids)

        seq_feat[:pad_len] = self.feature_default_value
        pos_feat[:pad_len] = self.feature_default_value
        seq_feat[sl] = seq_feat_filled
        pos_feat[sl] = pos_feat_filled

        # 7) 只在 next_type==1 且 next_id!=0 的位置写正样本 & 负样本
        pos_mask = (next_types == 1) & (next_ids != 0)
        if np.any(pos_mask):
            pos_ids_write = next_ids[pos_mask].astype(np.int32)
            pos_idx_global = np.nonzero(pos_mask)[0] + pad_len

            pos[pos_idx_global] = pos_ids_write

            # 负采样（不在 ts 的 item 集合里），向量化重采样
            # ts：整个 ext 里 type==1 的出现过的 item 集合（与你原逻辑一致）
            ts = {rec[0] for rec in ext if (rec[2] == 1 and rec[0])}
            ts_arr = np.fromiter(ts, dtype=np.int64) if len(ts) else np.empty((0,), dtype=np.int64)

            # 初次随机
            low, high = 1, self.itemnum + 1
            need = pos_idx_global.shape[0]
            neg_ids = np.random.randint(low, high, size=need, dtype=np.int64)

            if ts_arr.size > 0:
                # 矢量化重采样直到不在 ts
                # 用集合判断更快，但 numpy 里我们用 isin
                bad = np.isin(neg_ids, ts_arr)
                while np.any(bad):
                    neg_ids[bad] = np.random.randint(low, high, size=bad.sum(), dtype=np.int64)
                    bad = np.isin(neg_ids, ts_arr)

            neg[pos_idx_global] = neg_ids.astype(np.int32)

            # 构造负样本基础 feats（来自 item_feat_dict），再批量补全
            neg_feats_raw = []
            for x in neg_ids:
                base = self.item_feat_dict.get(str(int(x)))
                neg_feats_raw.append(base if base is not None else None)

            neg_feat_filled = self.batch_fill_missing_feat(neg_feats_raw, neg_ids)
            neg_feat[:pad_len] = self.feature_default_value
            neg_feat[pos_idx_global] = neg_feat_filled
        else:
            # 没有可用的正样本位置时，负样本与其特征保持默认
            neg_feat[:pad_len] = self.feature_default_value

        # 8) 把 None 的位置兜底为默认（与原逻辑保持）
        seq_feat = np.where(seq_feat == None, self.feature_default_value, seq_feat)
        pos_feat = np.where(pos_feat == None, self.feature_default_value, pos_feat)
        neg_feat = np.where(neg_feat == None, self.feature_default_value, neg_feat)

        return (
            seq, pos, neg,
            token_type, next_token_tp, next_action_tp,
            seq_feat, pos_feat, neg_feat
        )

    def __len__(self):
        """
        返回数据集长度，即用户数量

        Returns:
            usernum: 用户数量
        """
        return len(self.seq_offsets)

    # yuyu added start
    def gather_vecs(self, ids: np.ndarray, fid: str) -> np.ndarray:
        """
        向量化把一批 ids -> [N, dim] 向量（不存在的用 default_vec）
        ids: np.int64 一维
        """
        ids = np.asarray(ids, dtype=np.int64)
        default_vec = self._default_vec[fid]

        # 81：用预构建查表
        if fid in self._lookup:
            lk = self._lookup[fid]
            sk = lk["sorted_keys"]  # [K]
            M = lk["emb_matrix"]  # [K, dim]
            idx = np.searchsorted(sk, ids)
            hit = (idx < sk.shape[0]) & (sk[idx] == ids)
            idx_safe = np.clip(idx, 0, sk.shape[0] - 1)
            out = M[idx_safe]  # [N, dim]
            if not np.all(hit):
                out = out.copy()
                out[~hit] = default_vec
            return out

        # 82+：惰性分片，批量拉取
        store = self.json_stores.get(fid, None)
        dim = default_vec.shape[0]
        out = np.empty((ids.shape[0], dim), dtype=np.float32)

        if store is None:
            # 没有这个 fid 的 store：全默认
            out[:] = default_vec
            return out

        # 批量查询 -> 字典 {id: vec}
        batch = store.get_many(ids)  # 需要你在 JsonShardStore 里实现（见下节）
        # 按顺序写入
        miss_mask = np.ones((ids.shape[0],), dtype=bool)
        for i, x in enumerate(ids):
            vec = batch.get(int(x))
            if vec is not None:
                out[i] = vec
                miss_mask[i] = False
        if np.any(miss_mask):
            out[miss_mask] = default_vec
        return out

    # yuyu added end

    def _init_feat_info(self):
        """
        初始化特征信息, 包括特征缺省值和特征类型

        Returns:
            feat_default_value: 特征缺省值，每个元素为字典，key为特征ID，value为特征缺省值
            feat_types: 特征类型，key为特征类型名称，value为包含的特征ID列表
        """
        feat_default_value = {}
        feat_statistics = {}
        feat_types = {}
        feat_types['user_sparse'] = ['103', '104', '105', '109']
        feat_types['item_sparse'] = [
            '100',
            '117',
            '111',
            '118',
            '101',
            '102',
            '119',
            '120',
            '114',
            '112',
            '121',
            '115',
            '122',
            '116',
        ]
        feat_types['item_array'] = []
        feat_types['user_array'] = ['106', '107', '108', '110']
        feat_types['item_emb'] = self.mm_emb_ids
        feat_types['user_continual'] = []
        feat_types['item_continual'] = []

        for feat_id in feat_types['user_sparse']:
            feat_default_value[feat_id] = 0
            feat_statistics[feat_id] = len(self.indexer['f'][feat_id])
        for feat_id in feat_types['item_sparse']:
            feat_default_value[feat_id] = 0
            feat_statistics[feat_id] = len(self.indexer['f'][feat_id])
        for feat_id in feat_types['item_array']:
            feat_default_value[feat_id] = [0]
            feat_statistics[feat_id] = len(self.indexer['f'][feat_id])
        for feat_id in feat_types['user_array']:
            feat_default_value[feat_id] = [0]
            feat_statistics[feat_id] = len(self.indexer['f'][feat_id])
        for feat_id in feat_types['user_continual']:
            feat_default_value[feat_id] = 0
        for feat_id in feat_types['item_continual']:
            feat_default_value[feat_id] = 0
        for feat_id in feat_types['item_emb']:
            # miaoxin added start
            # Check if running locally and handle empty embedding dictionary
            is_local = not ('EVAL_DATA_PATH' in os.environ or 'TRAIN_DATA_PATH' in os.environ)
            
            if is_local and (feat_id not in self.mm_emb_dict or not self.mm_emb_dict[feat_id]):
                # Local environment with empty embedding dictionary
                EMB_SHAPE_DICT = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}
                emb_dim = EMB_SHAPE_DICT.get(feat_id, 32)
                print(f"⚠️  Using default dimension {emb_dim} for empty embedding feature {feat_id} (LOCAL mode)")
                feat_default_value[feat_id] = np.zeros(emb_dim, dtype=np.float32)
            else:
                # # Platform environment or local with valid embeddings - use original logic
                # feat_default_value[feat_id] = np.zeros(
                #     list(self.mm_emb_dict[feat_id].values())[0].shape[0], dtype=np.float32
                # )
                # yuyu added start
                EMB_SHAPE_DICT = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}
                emb_dim = EMB_SHAPE_DICT.get(feat_id, 32)
                feat_default_value[feat_id] = np.zeros(emb_dim, dtype=np.float32)
                # yuyu added end
            # miaoxin added end

        return feat_default_value, feat_types, feat_statistics

    # def fill_missing_feat(self, feat, item_id):
    #     if feat == None:
    #         feat = {}
    #     filled_feat = {}
    #     for k in feat.keys():
    #         filled_feat[k] = feat[k]
    #
    #     all_feat_ids = []
    #     for feat_type in self.feature_types.values():
    #         all_feat_ids.extend(feat_type)
    #     missing_fields = set(all_feat_ids) - set(feat.keys())
    #     for feat_id in missing_fields:
    #         filled_feat[feat_id] = self.feature_default_value[feat_id]
    #     for feat_id in self.feature_types['item_emb']:
    #         if item_id != 0 and self.indexer_i_rev[item_id] in self.mm_emb_dict[feat_id]:
    #             if type(self.mm_emb_dict[feat_id][self.indexer_i_rev[item_id]]) == np.ndarray:
    #                 filled_feat[feat_id] = self.mm_emb_dict[feat_id][self.indexer_i_rev[item_id]]
    #
    #     return filled_feat
    # 优先走惰性 + LRU；81 走已有字典 yuyu added start
    def fill_missing_feat(self, base_feat: dict, item_id: int):
        filled = dict(base_feat) if base_feat is not None else {}

        # 统一键为 str
        if filled:
            filled = {str(k): v for k, v in filled.items()}

        # 1) 先把所有需要的特征键都铺上默认值
        all_feat_ids = []
        for feat_list in self.feature_types.values():
            all_feat_ids.extend(str(x) for x in feat_list)

        for k in all_feat_ids:
            if k not in filled or filled[k] is None:
                filled[k] = self.feature_default_value[str(k)]

        # 2) 覆盖：如果 item_id 有，对多模态 emb 做惰性取 & 覆盖
        if item_id != 0:
            cid = self.indexer_i_rev[item_id]

            # 81（pkl）小表
            if '81' in self.feature_types['item_emb'] and '81' in self.mm_emb_dict:
                v = self.mm_emb_dict['81'].get(cid)
                if v is not None:
                    filled['81'] = v

            # 82+（json store）
            for fid in self.feature_types['item_emb']:
                if fid == '81':
                    continue
                store = self.json_stores.get(fid)
                if store is None:
                    continue
                v = store.get(cid)  # 现在是 O(1) 定位的版本
                if v is not None:
                    filled[fid] = v

        return filled

    def batch_fill_missing_feat(self, feats_list, ids_np):
        """
        批量补全特征：在每个样本的特征 dict 里补齐缺失字段，并一次性写入多模态 embedding。
        - feats_list: list[dict or None]，长度 N
        - ids_np: np.ndarray[int64]，长度 N（对应 item 或 user 的 id，用于从各 embedding 表里取向量）

        返回：np.ndarray(dtype=object, shape=[N])，每个元素是补全后的 dict
        """
        N = len(feats_list)
        out = np.empty((N,), dtype=object)

        # 1) 先把基础字典补齐（非多模态字段），缺失的用 feature_default_value
        #    注意：这里不假设 keys；按你现有的 self.feature_default_value 来兜底
        base_defaults = self.feature_default_value  # dict: key->default_val（你现有的）
        for i in range(N):
            d = {} if feats_list[i] is None else dict(feats_list[i])
            # 兜底基础字段
            for k, v in base_defaults.items():
                if k not in d or d[k] is None:
                    d[k] = v
            out[i] = d  # 先放进去，后面再补 embedding

        # 2) 批量补多模态 / embedding 字段：对每个 fid 一次 gather，然后写回每个样本的字典
        #    约定 key：用字符串 fid（比如 '81','82'）或你现有习惯（如 'mm_81'），按你原 fill_missing_feat 的 key 来。
        ids_np = np.asarray(ids_np, dtype=np.int64)
        for fid in self.mm_emb_ids:
            vecs = self.gather_vecs(ids_np, fid)  # [N, dim]
            key = fid  # 如果你原来用 'mm_81' 这样的 key，这里改成 f"mm_{fid}"
            for i in range(N):
                # 为了避免拷贝大数组，这里存 np.ndarray；如果你后面一定要 torch.Tensor，再在 collate_fn 里转
                out[i][key] = vecs[i]

        return out
    # yuyu added end

    @staticmethod
    def collate_fn(batch):
        """
        Args:
            batch: 多个__getitem__返回的数据
        Returns:
            seq, pos, neg, token_type, next_token_type, next_action_type: torch.Tensor
            seq_feat, pos_feat, neg_feat: 已打包成 Dict[str, torch.Tensor]（在CPU）
        """
        # 拆包
        seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat = zip(*batch)

        # 基本 ID / 掩码转张量
        seq = torch.from_numpy(np.array(seq))
        pos = torch.from_numpy(np.array(pos))
        neg = torch.from_numpy(np.array(neg))
        token_type = torch.from_numpy(np.array(token_type))
        next_token_type = torch.from_numpy(np.array(next_token_type))
        next_action_type = torch.from_numpy(np.array(next_action_type))

        # 注意：这里无法直接访问 self（静态方法）。我们用首个样本的结构做打包。
        # 将 tuple -> list，方便传给打包函数
        seq_feat_list = list(seq_feat)  # len = B, 每个是长度 L 的 list[dict]
        pos_feat_list = list(pos_feat)
        neg_feat_list = list(neg_feat)


        seq_feat_packed = MyDataset._pack_feature_batch(seq_feat_list)
        pos_feat_packed = MyDataset._pack_feature_batch(pos_feat_list)
        neg_feat_packed = MyDataset._pack_feature_batch(neg_feat_list)

        return (
            seq, pos, neg,
            token_type, next_token_type, next_action_type,
            seq_feat_packed, pos_feat_packed, neg_feat_packed
        )



class MyTestDataset(MyDataset):
    """
    测试数据集
    """

    def __init__(self, data_dir, args):
        super().__init__(data_dir, args)

    def _load_data_and_offsets(self):
        # miaoxin added start - 采用与MyDataset一致的懒加载机制
        # 不在主进程里打开文件；只保存路径与偏移表
        self._data_path = self.data_dir / "predict_seq.jsonl"
        self._data_file = None  # 每个 worker 进程懒打开
        with open(Path(self.data_dir, 'predict_seq_offsets.pkl'), 'rb') as f:
            self.seq_offsets = pickle.load(f)
        # miaoxin added end

    def _process_cold_start_feat(self, feat):
        """
        处理冷启动特征。训练集未出现过的特征value为字符串，默认转换为0.可设计替换为更好的方法。
        """
        processed_feat = {}
        for feat_id, feat_value in feat.items():
            if type(feat_value) == list:
                value_list = []
                for v in feat_value:
                    if type(v) == str:
                        value_list.append(0)
                    else:
                        value_list.append(v)
                processed_feat[feat_id] = value_list
            elif type(feat_value) == str:
                processed_feat[feat_id] = 0
            else:
                processed_feat[feat_id] = feat_value
        return processed_feat

    def __getitem__(self, uid):
        """
        获取单个用户的数据，并进行padding处理，生成模型需要的数据格式

        Args:
            uid: 用户在self.data_file中储存的行号
        Returns:
            seq: 用户序列ID
            token_type: 用户序列类型，1表示item，2表示user
            seq_feat: 用户序列特征，每个元素为字典，key为特征ID，value为特征值
            user_id: user_id eg. user_xxxxxx ,便于后面对照答案
        """
        user_sequence = self._load_user_data(uid)  # 动态加载用户数据

        ext_user_sequence = []
        for record_tuple in user_sequence:
            u, i, user_feat, item_feat, _, _ = record_tuple
            if u:
                if type(u) == str:  # 如果是字符串，说明是user_id
                    user_id = u
                else:  # 如果是int，说明是re_id
                    user_id = self.indexer_u_rev[u]
            if u and user_feat:
                if type(u) == str:
                    u = 0
                if user_feat:
                    user_feat = self._process_cold_start_feat(user_feat)
                ext_user_sequence.insert(0, (u, user_feat, 2))

            if i and item_feat:
                # 序列对于训练时没见过的item，不会直接赋0，而是保留creative_id，creative_id远大于训练时的itemnum
                if i > self.itemnum:
                    i = 0
                if item_feat:
                    item_feat = self._process_cold_start_feat(item_feat)
                ext_user_sequence.append((i, item_feat, 1))

        seq = np.zeros([self.maxlen + 1], dtype=np.int32)
        token_type = np.zeros([self.maxlen + 1], dtype=np.int32)
        seq_feat = np.empty([self.maxlen + 1], dtype=object)

        idx = self.maxlen

        ts = set()
        for record_tuple in ext_user_sequence:
            if record_tuple[2] == 1 and record_tuple[0]:
                ts.add(record_tuple[0])

        for record_tuple in reversed(ext_user_sequence[:-1]):
            i, feat, type_ = record_tuple
            feat = self.fill_missing_feat(feat, i)
            seq[idx] = i
            token_type[idx] = type_
            seq_feat[idx] = feat
            idx -= 1
            if idx == -1:
                break

        seq_feat = np.where(seq_feat == None, self.feature_default_value, seq_feat)

        return seq, token_type, seq_feat, user_id

    def __len__(self):
        """
        Returns:
            len(self.seq_offsets): 用户数量
        """
        with open(Path(self.data_dir, 'predict_seq_offsets.pkl'), 'rb') as f:
            temp = pickle.load(f)
        return len(temp)

    @staticmethod
    def collate_fn(batch):
        """
        将多个__getitem__返回的数据拼接成一个batch

        Args:
            batch: 多个__getitem__返回的数据

        Returns:
            seq: 用户序列ID, torch.Tensor形式
            token_type: 用户序列类型, torch.Tensor形式
            seq_feat: 用户序列特征, list形式
            user_id: user_id, str
        """
        seq, token_type, seq_feat, user_id = zip(*batch)
        seq = torch.from_numpy(np.array(seq))
        token_type = torch.from_numpy(np.array(token_type))
        seq_feat = list(seq_feat)

        return seq, token_type, seq_feat, user_id


def save_emb(emb, save_path):
    """
    将Embedding保存为二进制文件

    Args:
        emb: 要保存的Embedding，形状为 [num_points, num_dimensions]
        save_path: 保存路径
    """
    num_points = emb.shape[0]  # 数据点数量
    num_dimensions = emb.shape[1]  # 向量的维度
    print(f'saving {save_path}')
    with open(Path(save_path), 'wb') as f:
        f.write(struct.pack('II', num_points, num_dimensions))
        emb.tofile(f)


# miaoxin added start
def load_mm_emb_local(mm_path, feat_ids):
    """
    Load multimodal embedding features for LOCAL environment
    Handles smaller dataset and different file structure including part-* files
    """
    SHAPE_DICT = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}
    mm_emb_dict = {}
    
    print(f"🏠 Loading mm_emb in LOCAL mode from: {mm_path}")
    
    for feat_id in tqdm(feat_ids, desc='Loading mm_emb (Local)'):
        shape = SHAPE_DICT[feat_id]
        emb_dict = {}
        
        base_path = Path(mm_path, f'emb_{feat_id}_{shape}')
        
        if base_path.exists():
            # Try different file patterns
            pkl_files = list(base_path.glob('*.pkl'))
            json_files = list(base_path.glob('*.json'))
            part_files = list(base_path.glob('part-*'))
            
            print(f"📁 Found files in {base_path.name}: pkl={len(pkl_files)}, json={len(json_files)}, part={len(part_files)}")
            
            # Priority: pkl > json > part files
            if pkl_files:
                # Handle pickle files
                for pkl_file in pkl_files:
                    try:
                        with open(pkl_file, 'rb') as f:
                            file_emb_dict = pickle.load(f)
                            emb_dict.update(file_emb_dict)
                        print(f"📦 Loaded pickle: {pkl_file.name} ({len(file_emb_dict)} items)")
                    except Exception as e:
                        print(f"❌ Error loading pickle {pkl_file}: {e}")
            
            elif json_files or part_files:
                # Handle JSON and part files
                all_text_files = json_files + part_files
                
                for data_file in all_text_files:
                    try:
                        with open(data_file, 'r', encoding='utf-8') as file:
                            line_count = 0
                            for line in file:
                                line = line.strip()
                                if not line:
                                    continue
                                
                                try:
                                    data_dict_origin = json.loads(line)
                                    
                                    if 'emb' in data_dict_origin and 'anonymous_cid' in data_dict_origin:
                                        insert_emb = data_dict_origin['emb']
                                        cid = data_dict_origin['anonymous_cid']
                                        
                                        if isinstance(insert_emb, list):
                                            insert_emb = np.array(insert_emb, dtype=np.float32)
                                            
                                            if insert_emb.shape[0] != shape:
                                                continue
                                        
                                        emb_dict[cid] = insert_emb
                                        line_count += 1
                                        
                                    else:
                                        # For feat_id '81', part files might have different structure
                                        if feat_id == '81' and 'cid' in data_dict_origin:
                                            # Try alternative structure for feat_id 81
                                            cid = data_dict_origin['cid']
                                            if 'embedding' in data_dict_origin:
                                                insert_emb = data_dict_origin['embedding']
                                            elif 'emb' in data_dict_origin:
                                                insert_emb = data_dict_origin['emb']
                                            else:
                                                continue
                                                
                                            if isinstance(insert_emb, list):
                                                insert_emb = np.array(insert_emb, dtype=np.float32)
                                                if insert_emb.shape[0] == shape:
                                                    emb_dict[cid] = insert_emb
                                                    line_count += 1
                                        
                                except json.JSONDecodeError:
                                    continue
                                except Exception:
                                    continue
                            
                            if line_count > 0:
                                print(f"📊 Loaded {line_count} embeddings from {data_file.name}")
                                    
                    except Exception as file_error:
                        print(f"❌ Error reading {data_file}: {file_error}")
                        continue
            else:
                print(f"⚠️  No valid files found in {base_path}")
        else:
            print(f"📂 Directory {base_path} does not exist")
        
        mm_emb_dict[feat_id] = emb_dict
        print(f'✅ Feature #{feat_id}: loaded {len(emb_dict)} embeddings')
    
    return mm_emb_dict
# miaoxin added end

def load_mm_emb(mm_path, feat_ids):
    """
    加载多模态特征Embedding

    Args:
        mm_path: 多模态特征Embedding路径
        feat_ids: 要加载的多模态特征ID列表

    Returns:
        mm_emb_dict: 多模态特征Embedding字典，key为特征ID，value为特征Embedding字典（key为item ID，value为Embedding）
    """
    # miaoxin added start
    # Detect if running locally by checking environment
    is_local = not ('EVAL_DATA_PATH' in os.environ or 'TRAIN_DATA_PATH' in os.environ)
    
    if is_local:
        return load_mm_emb_local(mm_path, feat_ids)
    
    print("🚀 Loading mm_emb in PLATFORM mode")
    # miaoxin added end    
    SHAPE_DICT = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}
    mm_emb_dict = {}
    for feat_id in tqdm(feat_ids, desc='Loading mm_emb'):
        shape = SHAPE_DICT[feat_id]
        emb_dict = {}
        if feat_id != '81':
            try:
                base_path = Path(mm_path, f'emb_{feat_id}_{shape}')
                for json_file in base_path.glob('*.json'):
                    with open(json_file, 'r', encoding='utf-8') as file:
                        for line in file:
                            data_dict_origin = json.loads(line.strip())
                            insert_emb = data_dict_origin['emb']
                            if isinstance(insert_emb, list):
                                insert_emb = np.array(insert_emb, dtype=np.float32)
                            data_dict = {data_dict_origin['anonymous_cid']: insert_emb}
                            emb_dict.update(data_dict)
            except Exception as e:
                print(f"transfer error: {e}")
        if feat_id == '81':
            with open(Path(mm_path, f'emb_{feat_id}_{shape}.pkl'), 'rb') as f:
                emb_dict = pickle.load(f)
        mm_emb_dict[feat_id] = emb_dict

        true_bytes = dict_true_size_bytes(emb_dict)
        print(f'Loaded #{feat_id} mm_emb | dict size: {sys.getsizeof(emb_dict) / 1024 / 1024:.2f} MB')
        print(f"estimated(total)={pretty_size(true_bytes)}")
    return mm_emb_dict

def pretty_size(n_bytes: int) -> str:
    for unit in ["B","KB","MB","GB","TB"]:
        if n_bytes < 1024:
            return f"{n_bytes:.2f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.2f} PB"

def dict_true_size_bytes(d: dict) -> int:
    """估算字典总占用：容器 + 键对象 + 常见值类型（尤其是 ndarray 的 .nbytes）"""
    total = sys.getsizeof(d)  # 容器本身
    for k, v in d.items():
        # 键的大小（粗略估计，含对象头，不含共享/驻留优化的细微差异）
        total += sys.getsizeof(k)
        # 值的大小
        if isinstance(v, np.ndarray):
            total += v.nbytes + sys.getsizeof(v)  # 缓冲区 + 数组对象头
        elif isinstance(v, (bytes, bytearray)):
            total += len(v) + sys.getsizeof(v)
        elif isinstance(v, (str, int, float)):
            total += sys.getsizeof(v)
        elif isinstance(v, (list, tuple)):
            total += sys.getsizeof(v)
            for x in v:
                total += sys.getsizeof(x)
        elif isinstance(v, dict):
            # 递归（谨慎：深层结构可能较慢）
            total += dict_true_size_bytes(v)
        else:
            total += sys.getsizeof(v)
    return total