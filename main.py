import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import torch.nn as nn

from dataset import MyDataset
from model import BaselineModel

import torch.nn.functional as F
from valid_hr_ndcg import comprehensive_validation
from muon import Muon
from torch.optim.lr_scheduler import LinearLR, SequentialLR, LambdaLR

from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
torch.autograd.set_detect_anomaly(False) 

# yuyu added start
import random
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
# yuyu added end

# miaoxin added start
def setup_paths():
    """Setup paths for both platform and local environments"""
    is_platform = 'TRAIN_DATA_PATH' in os.environ
    
    if is_platform:
        print("🚀 Running on OFFICIAL PLATFORM")
        # Platform environment - use original env variables
        data_path = os.environ.get('TRAIN_DATA_PATH')
        log_path = os.environ.get('TRAIN_LOG_PATH')
        tf_events_path = os.environ.get('TRAIN_TF_EVENTS_PATH')
        ckpt_path = os.environ.get('TRAIN_CKPT_PATH')
    else:
        print("💻 Running on LOCAL ENVIRONMENT")
        # Local environment - set local paths
        local_data_dir = "/home/yuyu/Recommend_Systems/Tencent_GR_Codebase/TencentGR_1k"  # Your local data path
        base_dir = Path(local_data_dir).parent  # /scratch/e1101894/
        
        data_path = local_data_dir
        log_path = str(base_dir / "logs")
        tf_events_path = str(base_dir / "tf_events")
        ckpt_path = str(base_dir / "checkpoints")
        
        print(f"Local data path: {data_path}")
        print(f"Local log path: {log_path}")
        print(f"Local checkpoint path: {ckpt_path}")
    
    return is_platform, data_path, log_path, tf_events_path, ckpt_path

# miaoxin added end

def compute_infonce_loss(seq_embs, pos_embs, neg_embs, loss_mask, tau):
    
    if torch.isnan(seq_embs).any() or torch.isnan(pos_embs).any() or torch.isnan(neg_embs).any():
        print("⚠️ NaN detected in embeddings, returning zero loss")
        return torch.tensor(0.0, device=seq_embs.device, requires_grad=True)       
        
    hidden_size = neg_embs.size(-1)
    seq_embs = seq_embs / seq_embs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    pos_embs = pos_embs / pos_embs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    pos_logits = F.cosine_similarity(seq_embs, pos_embs, dim=-1).unsqueeze(-1)
    writer.add_scalar("Model/nce_pos_logits", pos_logits.mean().item())
    neg_embs = neg_embs / neg_embs.norm(dim=-1, keepdim=True).clamp(min=1e-8)   

    neg_embedding_all = neg_embs.reshape(-1, hidden_size)
    neg_logits = torch.matmul(seq_embs, neg_embedding_all.transpose(-1, -2))
    writer.add_scalar("Model/nce_neg_logits", neg_logits.mean().item())
    logits = torch.cat([pos_logits, neg_logits], dim=-1)
    logits = logits[loss_mask.bool()] / tau
    labels = torch.zeros(logits.size(0), device=logits.device, dtype=torch.int64)
    loss = F.cross_entropy(logits, labels)
    return loss

# miaoxin added start
def compute_inbatch_rank_loss(log_feats, pos_embs, loss_mask, tau_rank=0.2, topk=3):
    """
    批内排行损失（只使用每个样本自己时刻的正样本集合做候选，不把别人当负样本）：
    - 对所有监督位置(i.e., next_token_type==1)提取 q 和 p
    - 计算 S = q @ p^T 的相似度矩阵（归一化后的余弦）
    - 对每一行取 topk（包含自身正样本），用交叉熵让“自身正样本”成为第1名
    """
    if torch.isnan(log_feats).any() or torch.isnan(pos_embs).any() or torch.isnan(loss_mask).any():
        print("⚠️ NaN detected in embeddings, returning zero loss")
        return torch.tensor(0.0, device=pos_embs.device, requires_grad=True)    
    # 取监督位置
    b, t = (loss_mask == 1).nonzero(as_tuple=True)
    if b.numel() == 0:
        return torch.zeros([], device=log_feats.device)

    q = log_feats[b, t]        # [M, D]
    p = pos_embs[b, t]         # [M, D]
    M = q.size(0)

    # L2 归一化后cos相似
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    p = p / p.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    # 批内相似度矩阵（只在正样本集合上）
    sims = torch.matmul(q, p.transpose(0, 1))  # [M, M]

    # 每行选Top-K候选
    k = min(topk, M)
    topk_vals, topk_idx = torch.topk(sims, k=k, dim=1)  # [M, k], [M, k]

    # 确保自身正样本在候选里；若不在，则把最后一列替换为自身索引
    arange_M = torch.arange(M, device=q.device)
    has_self = (topk_idx == arange_M.unsqueeze(1)).any(dim=1)  # [M]
    if not has_self.all():
        # 把最后一列强制换成自身，并更新对应分数
        #topk_idx[~has_self, -1] = arange_M[~has_self]
        #topk_vals[~has_self, -1] = sims[~has_self, arange_M[~has_self]]
        # 创建新的索引和值张量，避免原位修改
        new_topk_idx = topk_idx.clone()
        new_topk_vals = topk_vals.clone()
        
        # 把最后一列强制换成自身，并更新对应分数
        mask_no_self = ~has_self
        new_topk_idx[mask_no_self, -1] = arange_M[mask_no_self]
        new_topk_vals[mask_no_self, -1] = sims[mask_no_self, arange_M[mask_no_self]]
        
        topk_idx = new_topk_idx
        topk_vals = new_topk_vals        

    # 标签：在候选里的“自身正样本”位置
    labels = (topk_idx == arange_M.unsqueeze(1)).nonzero(as_tuple=True)[1]  # [M]

    # 交叉熵（温度缩放）
    loss_rank = F.cross_entropy(topk_vals / tau_rank, labels)
    return loss_rank

# miaoxin added end

# miaoxin added start
def compute_infonce_loss_with_neighbors(seq_embs, pos_embs, neg_embs, loss_mask, tau, seq, pos, close_item_num=3, normalize_weights=True):
    """
    InfoNCE loss with neighboring items as additional positives with weighted importance
    
    Args:
        close_item_num: number of neighboring items to consider on each side (default=3)
        normalize_weights: whether to normalize weights so they sum to 1.0 (default=True)
    """
    hidden_size = neg_embs.size(-1)
    batch_size, seq_len = seq.size()
    
    # Normalize embeddings
    seq_embs = seq_embs / seq_embs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    pos_embs = pos_embs / pos_embs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    neg_embs = neg_embs / neg_embs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    
    # Compute negative logits
    neg_embedding_all = neg_embs.reshape(-1, hidden_size)
    neg_logits = torch.matmul(seq_embs, neg_embedding_all.transpose(-1, -2))
    
    total_loss = 0
    valid_count = 0
    
    for b in range(batch_size):
        for t in range(seq_len):
            if loss_mask[b, t] and pos[b, t] != 0:  # Valid position with positive item
                pos_sims = []
                pos_weights = []
                
                # True positive (weight = 1.0)
                true_pos_sim = F.cosine_similarity(seq_embs[b, t:t+1], pos_embs[b, t:t+1], dim=-1)
                pos_sims.append(true_pos_sim)
                pos_weights.append(1.0)
                
                # Neighboring items with decreasing weights
                for offset in range(-close_item_num, close_item_num + 1):
                    if offset == 0:  # Skip true positive position
                        continue
                        
                    neighbor_pos = t + offset
                    if 0 <= neighbor_pos < seq_len and seq[b, neighbor_pos] != 0:
                        # Calculate weight based on distance: 0.5^abs(offset)
                        weight = 0.5 ** abs(offset)
                        
                        neighbor_sim = F.cosine_similarity(
                            seq_embs[b, t:t+1], 
                            seq_embs[b, neighbor_pos:neighbor_pos+1], 
                            dim=-1
                        )
                        pos_sims.append(neighbor_sim)
                        pos_weights.append(weight)
                
                if pos_sims:
                    pos_sims = torch.stack(pos_sims)  # [num_positives]
                    pos_weights = torch.tensor(pos_weights, device=seq.device)  # [num_positives]
                    
                    # Normalize weights if requested
                    if normalize_weights:
                        pos_weights = pos_weights / pos_weights.sum()
                    
                    current_neg_logits = neg_logits[b, t]  # [total_neg_samples]
                    
                    # Create logits combining weighted positives and negatives
                    all_logits = torch.cat([pos_sims, current_neg_logits]) / tau
                    
                    # Create weighted targets
                    targets = torch.zeros_like(all_logits)
                    targets[:len(pos_sims)] = pos_weights
                    
                    # Use weighted binary cross entropy loss
                    loss = F.binary_cross_entropy_with_logits(all_logits, targets, reduction='mean')
                    total_loss += loss
                    valid_count += 1
    
    return total_loss / max(valid_count, 1)
# miaoxin added end
    
    
def get_args():
    parser = argparse.ArgumentParser()

    # Train params
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--maxlen', default=101, type=int)

    # Baseline Model construction
    parser.add_argument('--hidden_units', default=128, type=int)
    parser.add_argument('--num_blocks', default=4, type=int)
    parser.add_argument('--num_epochs', default=6, type=int)
    parser.add_argument('--num_heads', default=4, type=int)
    parser.add_argument('--dropout_rate', default=0.2, type=float)
    parser.add_argument('--l2_emb', default=0.01, type=float)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--inference_only', action='store_true')
    parser.add_argument('--state_dict_path', default=None, type=str)
    parser.add_argument('--norm_first', action='store_true')

    # MMemb Feature ID
    parser.add_argument('--mm_emb_id', nargs='+', default=['81', '82'], type=str, choices=[str(s) for s in range(81, 87)])
    
    #miaoxin  added
    parser.add_argument('--info_nce_tau', default=0.06, type=float, help='InfoNCE temperature')
    # Warmup params
    parser.add_argument('--warmup_steps', default=0, type=int, help='线性warmup的步数；<=0则按warmup_ratio计算')
    parser.add_argument('--warmup_ratio', default=0.05, type=float, help='按总训练步数的比例计算warmup步数')    
    
    # leon modification
    # Gradient-Guided Adaptive Weighter
    parser.add_argument('--weighter_enabled', action='store_true', help='Enable gradient-guided adaptive weighter')
    parser.add_argument('--weighter_lambda_a', default=1.0, type=float, help='lambda_a in weighter')
    parser.add_argument('--weighter_lambda_b', default=1.0, type=float, help='lambda_b in weighter')
    parser.add_argument('--weighter_T', default=0.5, type=float, help='temperature T for weight computation')
    parser.add_argument('--weighter_ema_decay', default=0.9, type=float, help='EMA decay for loss smoothing (0-1)')
    parser.add_argument('--weighter_start_steps', default=100, type=int, help='Number of steps to wait before using adaptive weights')
    
    # Ranking-Driven Enhancer
    parser.add_argument('--enhancer_enabled', action='store_true')
    parser.add_argument('--enhancer_m', type=int, default=5)
    parser.add_argument('--enhancer_alpha', type=float, default=0.9)
    parser.add_argument('--enhancer_hard_weight', type=float, default=1.0)
    parser.add_argument('--enhancer_chunk_size', type=int, default=64)
    
    parser.add_argument('--max_grad_norm', default=1.0, type=float)

    args = parser.parse_args()

    return args


if __name__ == '__main__':
    # miaoxin added start
    is_platform, data_path, log_path, tf_events_path, ckpt_path = setup_paths()
    # miaoxin added end
    # yuyu added start
    set_seed(42)
    # yuyu added end       
    
    ''' miaoxin comment out start    
    Path(os.environ.get('TRAIN_LOG_PATH')).mkdir(parents=True, exist_ok=True)
    Path(os.environ.get('TRAIN_TF_EVENTS_PATH')).mkdir(parents=True, exist_ok=True)
    log_file = open(Path(os.environ.get('TRAIN_LOG_PATH'), 'train.log'), 'w')
    writer = SummaryWriter(os.environ.get('TRAIN_TF_EVENTS_PATH'))
    # global dataset
    data_path = os.environ.get('TRAIN_DATA_PATH')
    ''' 
    #miaoxin comment out end
    # miaoxin added start
    Path(log_path).mkdir(parents=True, exist_ok=True)
    Path(tf_events_path).mkdir(parents=True, exist_ok=True)
    Path(ckpt_path).mkdir(parents=True, exist_ok=True)  # Also create checkpoint directory
    log_file = open(Path(log_path, 'train.log'), 'w')
    writer = SummaryWriter(tf_events_path)
    # miaoxin added end    

    args = get_args()
    # miaoxin added start
    args.is_platform = is_platform  # Add platform flag to args
    # miaoxin added end  
    # miaoxin added start
    # Check device availability
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  CUDA not available, switching to CPU")
        args.device = 'cpu'
    
    print(f"Using device: {args.device}")
    # miaoxin added end        
    dataset = MyDataset(data_path, args)

    train_dataset, valid_dataset = torch.utils.data.random_split(dataset, [0.9, 0.1])
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=8, collate_fn=dataset.collate_fn,
        pin_memory=True,
        persistent_workers=True, 
        prefetch_factor=2
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=dataset.collate_fn, 
        pin_memory=True,
        persistent_workers=True, 
        prefetch_factor=2
    )
    usernum, itemnum = dataset.usernum, dataset.itemnum
    feat_statistics, feat_types = dataset.feat_statistics, dataset.feature_types

    model = BaselineModel(usernum, itemnum, feat_statistics, feat_types, args).to(args.device)

    # ---- create ranking_head BEFORE building optimizers (so we can include its params in optimizer) ----
    D = model.item_emb.weight.shape[1] if hasattr(model, 'item_emb') else args.hidden_units
    # small MLP ranking head
    ranking_head = nn.Sequential(
        nn.Linear(D, max(D // 2, 32)),
        nn.ReLU(inplace=True),
        nn.Linear(max(D // 2, 32), 1)
    ).to(args.device)
    
    # init weights
    for p in ranking_head.parameters():
        if p.ndim >= 2:
            nn.init.xavier_normal_(p)

    # init model params (xavier for matrices)
    for name, param in model.named_parameters():
        if param.ndim >= 2:
            try:
                torch.nn.init.xavier_normal_(param.data)
            except Exception:
                pass

    # zero first row for padding idxs as before
    try:
        model.pos_emb.weight.data[0, :] = 0
        model.item_emb.weight.data[0, :] = 0
        model.user_emb.weight.data[0, :] = 0
        for k in model.sparse_emb:
            model.sparse_emb[k].weight.data[0, :] = 0
    except Exception:
        pass

    epoch_start_idx = 1

    if args.state_dict_path is not None:
        try:
            model.load_state_dict(torch.load(args.state_dict_path, map_location=torch.device(args.device)))
            tail = args.state_dict_path[args.state_dict_path.find('epoch=') + 6 :]
            epoch_start_idx = int(tail[: tail.find('.')]) + 1
        except:
            print('failed loading state_dicts, pls check file path: ', end="")
            print(args.state_dict_path)
            raise RuntimeError('failed loading state_dicts, pls check file path!')

    raw_model = model
    embed_params = [p for n, p in raw_model.named_parameters() if 'embed' in n]
    head_params = [p for n, p in raw_model.named_parameters() if 'head' in n]
    scalar_params = [p for p in raw_model.parameters() if p.ndim < 2]
    hall = set(embed_params + scalar_params + head_params)
    hidden_matrix_params = [p for p in raw_model.parameters() if p not in hall and p.ndim >= 2]
    other_params = [p for p in raw_model.parameters() if p not in set(embed_params + scalar_params + hidden_matrix_params)]
    
    # miaoxin added fix start - reduced learning rates for stability
    optimizer1 = torch.optim.AdamW(
        embed_params + scalar_params + head_params,
        lr=args.lr,
        betas=(0.8, 0.95),
        eps=1e-10,
        weight_decay=0.0,
        fused=True if torch.cuda.is_available() else False
    )
    optimizer2 = Muon(
        hidden_matrix_params + other_params,
        lr=args.lr,
        momentum=0.95,
        weight_decay=args.l2_emb
    )
    # miaoxin added fix end
    optimizers = [optimizer1, optimizer2]

    # 根据总训练步数构建 warmup 调度器
    total_train_steps = max(1, args.num_epochs * len(train_loader))
    warmup_steps = args.warmup_steps if args.warmup_steps > 0 else int(args.warmup_ratio * total_train_steps)
    # scheduler = build_warmup_scheduler(optimizer, warmup_steps)
    def decay_lambda_factory(total_iters, warmup):
        decay_steps = max(1, total_iters - warmup)
        def decay_lambda(s):
            return max(0.0, 1.0 - float(s) / float(decay_steps))
        return decay_lambda
    warmup1 = LinearLR(optimizer1, start_factor=1e-6, end_factor=1.0, total_iters=warmup_steps)
    lambda1 = LambdaLR(optimizer1, lr_lambda=decay_lambda_factory(total_train_steps, warmup_steps))
    scheduler1 = SequentialLR(optimizer1, schedulers=[warmup1, lambda1], milestones=[warmup_steps])

    warmup2 = LinearLR(optimizer2, start_factor=1e-6, end_factor=1.0, total_iters=warmup_steps)
    lambda2 = LambdaLR(optimizer2, lr_lambda=decay_lambda_factory(total_train_steps, warmup_steps))
    scheduler2 = SequentialLR(optimizer2, schedulers=[warmup2, lambda2], milestones=[warmup_steps])    

    best_val_ndcg, best_val_hr = 0.0, 0.0
    best_test_ndcg, best_test_hr = 0.0, 0.0
    T = 0.0
    t0 = time.time()
    global_step = 0
    
    # ----------------- weighter state (for Gradient-Guided Adaptive Weighter) -----------------
    weighter_enabled = getattr(args, 'weighter_enabled', False)
    if weighter_enabled:
        # EMA smoothed historical loss estimates (initialized as None and set at first update)
        retrieval_loss_ema = None
        ranking_loss_ema = None
        # step counter for weighter warmup
        weighter_step = 0
        # useful hyperparams
        lambda_a = args.weighter_lambda_a
        lambda_b = args.weighter_lambda_b
        T_weighter = args.weighter_T
        ema_decay = args.weighter_ema_decay
        weighter_start_steps = args.weighter_start_steps
        EPS = 1e-8
    else:
        retrieval_loss_ema = ranking_loss_ema = None
        weighter_step = 0
        lambda_a = lambda_b = T_weighter = ema_decay = weighter_start_steps = None
        EPS = 1e-8
    # ------------------------------------------------------------------------------------------

    print(f"🔍 Starting comprehensive validation before training...")

    
    print("Start training")
    for epoch in range(epoch_start_idx, args.num_epochs + 1):
        model.train()
        if args.inference_only:
            break
        current_beta = 1.0 if epoch <= 3 else 1.0
        for step, batch in tqdm(enumerate(train_loader), total=len(train_loader)):
            seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat = batch
            # === 把打包好的 Dict[str, Tensor] 一次性搬到 GPU，避免在模型里多次 .to() ===
            if isinstance(seq_feat, dict):
                seq_feat = {k: v.to(args.device, non_blocking=True) for k, v in seq_feat.items()}
            if isinstance(pos_feat, dict):
                pos_feat = {k: v.to(args.device, non_blocking=True) for k, v in pos_feat.items()}
            if isinstance(neg_feat, dict):
                neg_feat = {k: v.to(args.device, non_blocking=True) for k, v in neg_feat.items()}            
            seq = seq.to(args.device)
            pos = pos.to(args.device)
            #neg = neg.to(args.device)
            token_type = token_type.to(args.device)
            next_token_type = next_token_type.to(args.device)

            for opt in optimizers:
                opt.zero_grad()

            #leon modification: use autocast for mixed precision during forward/loss computation
            with autocast():
                log_feats = model.log2feats(seq, token_type, seq_feat)
                pos_embs = model.feat2emb(pos, pos_feat, include_user=False)
                neg_embs = model.feat2emb(neg, neg_feat, include_user=False)
                effective_tau = args.info_nce_tau / current_beta  

                retrieval_loss = compute_infonce_loss(
                    log_feats, pos_embs, neg_embs, next_token_type, effective_tau
                )         
              
                ranking_loss = compute_inbatch_rank_loss(
                    log_feats, pos_embs, next_token_type,
                    tau_rank=0.2, topk=21
                )
            retrieval_loss_val = float(retrieval_loss.detach().cpu().item())
            ranking_loss_val  = float(ranking_loss.detach().cpu().item())
            # ---------- combine via Gradient-Guided Adaptive Weighter ----------
            if weighter_enabled:
                # increment internal counter
                weighter_step += 1

                # initialize EMAs on first use
                if retrieval_loss_ema is None:
                    retrieval_loss_ema = retrieval_loss_val
                if ranking_loss_ema is None:
                    ranking_loss_ema = ranking_loss_val

                # update EMA (use detached scalar floats to avoid graph issues)
                retrieval_loss_ema = ema_decay * retrieval_loss_ema + (1.0 - ema_decay) * retrieval_loss_val
                ranking_loss_ema = ema_decay * ranking_loss_ema + (1.0 - ema_decay) * ranking_loss_val

                # by default, don't use adaptive weighting at very beginning (warmup)
                if weighter_step <= weighter_start_steps:
                    w_a = 0.5
                    w_b = 0.5
                else:
                    # compute ratios r_a, r_b as current / ema_prev (paper uses L^t / L^{t-1} idea)
                    r_a = (retrieval_loss_val + EPS) / (retrieval_loss_ema + EPS)
                    r_b = (ranking_loss_val + EPS) / (ranking_loss_ema + EPS)

                    # compute adaptive scores (paper uses exponential-like mapping; we implement numerically stable variant)
                    exp_a = lambda_a * math.exp(r_a / T_weighter)
                    exp_b = lambda_b * math.exp(r_b / T_weighter)
                    denom = (exp_a + exp_b + EPS)
                    w_a = exp_a / denom
                    w_b = exp_b / denom

                # optionally clip to avoid degenerate single-task dominance
                min_w, max_w = 0.01, 0.99
                w_a = max(min_w, min(max_w, w_a))
                w_b = max(min_w, min(max_w, w_b))
                
                # ---------------- Ranking-Driven Enhancer (memory-friendly) ----------------
                enhancer_enabled = getattr(args, 'enhancer_enabled', False)
                if enhancer_enabled:
                    # assume neg_embs shape is [B, L, K, D] or [B, L, D] (K==1)
                    hard_loss_accum = None
                    try:
                        if neg_embs.dim() == 4:
                            B, L, K, Dn = neg_embs.shape
                            # normalize
                            seq_norm = log_feats / log_feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                            neg_norm = neg_embs / neg_embs.norm(dim=-1, keepdim=True).clamp(min=1e-8)

                            chunk = args.enhancer_chunk_size
                            retrieval_chunks = []
                            ranking_chunks = []
                            for start in range(0, K, chunk):
                                end = min(K, start + chunk)
                                neg_chunk = neg_norm[:, :, start:end, :]  # [B,L,C,D]
                                # retrieval scores cosine
                                r_chunk = torch.einsum('bld,blcd->blc', seq_norm, neg_chunk)  # [B,L,C]
                                retrieval_chunks.append(torch.sigmoid(r_chunk))
                                # ranking head: flatten then forward then sigmoid
                                neg_flat = neg_chunk.reshape(-1, Dn)
                                rank_logits_flat = ranking_head(neg_flat).squeeze(-1)
                                ranking_chunks.append(torch.sigmoid(rank_logits_flat.view(B, L, -1)))
                            retrieval_scores = torch.cat(retrieval_chunks, dim=2)  # [B,L,K]
                            ranking_scores = torch.cat(ranking_chunks, dim=2)      # [B,L,K]

                            EPS_small = 1e-8
                            rel = retrieval_scores * (retrieval_scores / (ranking_scores + EPS_small) - 1.0)  # [B,L,K]

                            sup_b, sup_t = (next_token_type == 1).nonzero(as_tuple=True)
                            if sup_b.numel() > 0:
                                m_top = min(args.enhancer_m, K)
                                topk_vals, topk_idx = torch.topk(rel[sup_b, sup_t, :], k=m_top, dim=1)  # [M, m_top]
                                # prepare q and pos
                                q_vecs = log_feats[sup_b, sup_t, :]  # [M,D]
                                pos_vecs = pos_embs[sup_b, sup_t, :]  # [M,D]
                                qn = q_vecs / q_vecs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                                posn = pos_vecs / pos_vecs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                                pos_sim = (qn * posn).sum(dim=-1, keepdim=True)  # [M,1]

                                neg_for_positions = neg_embs[sup_b, sup_t, :, :]  # [M, K, D]
                                idx_expand = topk_idx.unsqueeze(-1).expand(-1, -1, neg_for_positions.size(-1))  # [M,m_top,D]
                                hard_neg_vecs = torch.gather(neg_for_positions, dim=1, index=idx_expand)  # [M,m_top,D]
                                hard_negn = hard_neg_vecs / hard_neg_vecs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                                qn_exp = qn.unsqueeze(1).expand(-1, m_top, -1)
                                hard_sim = (qn_exp * hard_negn).sum(dim=-1)  # [M,m_top]
                                margin = 0.2
                                margin_losses = torch.relu(margin + pos_sim - hard_sim)  # [M, m_top]
                                hard_loss = margin_losses.mean()
                                hard_loss_accum = hard_loss
                                writer.add_scalar('Enhancer/hard_loss', hard_loss_accum.item(), global_step)

                                # potential favorites fraction
                                potential_mask = ranking_scores[sup_b, sup_t, :] > args.enhancer_alpha
                                pot_frac = potential_mask.float().mean().item()
                                writer.add_scalar('Enhancer/potential_frac', pot_frac, global_step)

                            else:
                                hard_loss_accum = None
                        else:
                            hard_loss_accum = None
                    except Exception as e:
                        print("Enhancer runtime warning:", e)
                        hard_loss_accum = None

                    if hard_loss_accum is not None:
                        retrieval_loss = retrieval_loss + args.enhancer_hard_weight * hard_loss_accum
                # ----------------------------------------------------------------------
                # combine
                loss = w_a * retrieval_loss + w_b * ranking_loss
                # logging weights
                writer.add_scalar('Weighter/w_retrieval', w_a, global_step)
                writer.add_scalar('Weighter/w_ranking', w_b, global_step)
                writer.add_scalar('Weighter/ema_retrieval', retrieval_loss_ema, global_step)
                writer.add_scalar('Weighter/ema_ranking', ranking_loss_ema, global_step)
            else:
                # fallback: original static combination
                loss = retrieval_loss + 0.1 * ranking_loss

            l2_reg = torch.tensor(0., device=loss.device)
            for param in model.item_emb.parameters():
                l2_reg = l2_reg + torch.norm(param)
            loss = loss + args.l2_emb * l2_reg                    
           
            # miaoxin added end            

            if global_step%100 == 0:
                log_json = json.dumps(
                    {'global_step': global_step, 'loss': loss.item(), 'epoch': epoch, 'time': time.time()}
                )
                log_file.write(log_json + '\n')
                log_file.flush()
                print(log_json)

            writer.add_scalar('Loss/train', loss.item(), global_step)

            global_step += 1


            #leon modification
            scaler.scale(loss).backward()     
            
            # after scaler.scale(loss).backward()
            max_grad_norm = getattr(args, 'max_grad_norm', 1.0)  # add arg if needed

            # optional: gradient clipping across all model params (clip by global norm)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)       

            for opt in optimizers:
                try:
                    scaler.step(opt)
                except Exception as e:
                    # fallback: if optimizer incompatible with scaler, do normal step (rare)
                    print(f"Warning: scaler.step failed for optimizer with error {e}, fallback to normal step")
                    opt.step()
            scaler.update()
            
            # scheduler step (keep after optimizers)
            try:
                scheduler1.step()
                scheduler2.step()
            except Exception:
                pass
            current_lr1 = scheduler1.get_last_lr()[0]
            current_lr2 = scheduler2.get_last_lr()[0]

            writer.add_scalar('LR1', current_lr1, global_step)
            writer.add_scalar('LR2', current_lr2, global_step)               

        model.eval()
        valid_loss_sum = 0
        with torch.no_grad():        
            for step, batch in tqdm(enumerate(valid_loader), total=len(valid_loader)):
                seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat = batch
                # === 把打包好的 Dict[str, Tensor] 一次性搬到 GPU，避免在模型里多次 .to() ===
                if isinstance(seq_feat, dict):
                    seq_feat = {k: v.to(args.device, non_blocking=True) for k, v in seq_feat.items()}
                if isinstance(pos_feat, dict):
                    pos_feat = {k: v.to(args.device, non_blocking=True) for k, v in pos_feat.items()}
                if isinstance(neg_feat, dict):
                    neg_feat = {k: v.to(args.device, non_blocking=True) for k, v in neg_feat.items()}                 
                seq = seq.to(args.device)
                pos = pos.to(args.device)
                token_type = token_type.to(args.device)
                next_token_type = next_token_type.to(args.device)

                with autocast():
                    log_feats = model.log2feats(seq, token_type, seq_feat)
                    pos_embs = model.feat2emb(pos, pos_feat, include_user=False)
                    neg_embs = model.feat2emb(neg, neg_feat, include_user=False) #miaoxin added
                    effective_tau = args.info_nce_tau / current_beta
           
                    loss = compute_infonce_loss( #valid loss
                        log_feats, pos_embs, neg_embs, next_token_type, effective_tau
                    )                 
                    
                valid_loss_sum += loss.item()
        valid_loss_sum /= len(valid_loader)
        writer.add_scalar('Loss/valid', valid_loss_sum, global_step)  

        print(f"🔍 Starting comprehensive validation for epoch {epoch}...")   
        
        save_dir = Path(os.environ.get('TRAIN_CKPT_PATH'), f"global_step{global_step}.valid_loss={valid_loss_sum:.4f}")
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / "model.pt")

    print("Done")
    writer.close()
    log_file.close()
