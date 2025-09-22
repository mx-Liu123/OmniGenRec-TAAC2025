# miaoxin added start
import torch
import numpy as np
from tqdm import tqdm
from collections import Counter, defaultdict
import math

def _get_base_dataset(ds):
    base = ds
    while hasattr(base, "dataset"):
        base = base.dataset
    return base

def _prepare_allowed_item_pool(itemnum, valid_keys):
    """Return a sorted np.array of all valid item ids in [1..itemnum]."""
    allowed = [i for i in range(1, itemnum + 1) if str(i) in valid_keys]
    return np.array(sorted(allowed), dtype=np.int64)

def _deterministic_negatives(rs, allowed_pool, forbid_set, need):
    """
    Sample EXACTLY `need` unique negatives deterministically.
    - rs: np.random.RandomState
    - allowed_pool: np.array of candidate ids (valid items)
    - forbid_set: python set of ids to exclude
    """
    # Fast path: filter allowed_pool once
    mask = np.ones(len(allowed_pool), dtype=bool)
    if forbid_set:
        # exclude forbidden
        # (vectorize using np.isin is fine; allowed_pool is dense)
        mask &= ~np.isin(allowed_pool, list(forbid_set), assume_unique=False)
    candidates = allowed_pool[mask]
    if len(candidates) < need:
        # If not enough, just bail with whatever we have (shouldn't happen in real data)
        return candidates.tolist()

    # Deterministic choice without replacement
    idx = rs.choice(len(candidates), size=need, replace=False)
    negs = candidates[idx]
    # Keep a stable order (sort) to make per-user candidate list identical across runs
    negs.sort()
    return negs.tolist()

# miaoxin added start
def build_popularity_map(base_ds):
    """Build item popularity mapping from dataset statistics if available"""
    try:
        # Try to get from dataset if it has popularity info
        if hasattr(base_ds, 'item_popularity'):
            return base_ds.item_popularity
        
        # Otherwise, build from sequence data (approximation)
        item_counts = Counter()
        total_users = len(base_ds.seq_offsets)
        sample_size = min(1000, total_users)  # Sample to avoid expensive full scan
        
        for uid in range(0, total_users, max(1, total_users // sample_size)):
            try:
                user_data = base_ds._load_user_data(uid)
                for record in user_data:
                    _, item_id, _, _, _, _ = record
                    if item_id and item_id != 0:
                        item_counts[str(item_id)] += 1
            except:
                continue
        
        # Normalize to get popularity scores
        max_count = max(item_counts.values()) if item_counts else 1
        popularity_map = {k: v / max_count for k, v in item_counts.items()}
        return popularity_map
    except:
        return {}

@torch.no_grad()
def comprehensive_validation(model, valid_loader, device, global_step, writer, args, verbose=True, max_users=200, need=9999):
    """
    Accurate HR@10 / NDCG@10 validation with comprehensive diagnostics:
    - μ_neg(Δt) curves for Δt 1-15
    - τ estimation (denominator and τ* for p=10,50,90)
    - MRR@10, Sharpness, Position-NDCG, Duplicate-in-TopK
    - Coverage@10, Diversity@10, User buckets
    - N_eff, Popularity bias analysis
    """
    model.eval()

    rng_state = np.random.get_state()
    rs_global = np.random.RandomState(20250808)

    # Basic metrics
    total_users = 0
    hits_at_10 = 0
    ndcg_at_10_sum = 0.0

    # Initialize diagnostics
    diagn = {
        # Core metrics
        "margins": [],                    # s_pos - s_neg_hard
        "sharpness": [],                  # top1 - top2
        "neff": [],                       # effective #negatives @ tau_ref
        "mrr10_sum": 0.0,
        "pos_contrib": [0] * 10,          # position-wise NDCG contribution
        
        # Diversity & Coverage
        "cov_items": set(),               # coverage tracking
        "diversity": [],                  # intra-list diversity
        "dup_in_topk": 0,                 # duplicates in topK
        
        # User buckets (by sequence length)
        "len_bins": {
            "≤5": {"hr": 0, "ndcg": 0, "n": 0},
            "6–20": {"hr": 0, "ndcg": 0, "n": 0},
            ">20": {"hr": 0, "ndcg": 0, "n": 0}
        },
        
        # Popularity analysis
        "pop_rec": [],                    # recommended items popularity
        "pop_pos": [],                    # positive items popularity
        
        # Time-based analysis (for μ_neg(Δt))
        "time_analysis": defaultdict(list),  # Δt -> list of similarities
        "user_sequences": [],             # store (b_idx, seq_lens) for time analysis
        
        # τ estimation components
        "tau_denominators": [],           # s_pos - s_neg_hard (for custom p)
        "pos_scores": [],
        "neg_hard_scores": [],
        
        # User-Item similarity analysis
        "user_item_sims": [],             # similarities between user emb and item embs
        "user_pos_sims": [],              # similarities between user emb and positive items
        "user_neg_sims": [],              # similarities between user emb and negative items
        
        # Hard/Easy negative ratios
        "hard_neg_count": 0,              # negatives with similarity > pos_sim - margin_threshold
        "easy_neg_count": 0,              # negatives with similarity < global_neg_mean
        "total_neg_count": 0,             # total negative samples evaluated
    }

    tau_ref = 0.07  # Reference temperature for N_eff calculation

    base_ds = _get_base_dataset(valid_loader.dataset)
    itemnum = base_ds.itemnum
    item_feat_dict = base_ds.item_feat_dict
    fill_missing_feat = base_ds.fill_missing_feat
    feat_types = base_ds.feature_types
    valid_keys = set(item_feat_dict.keys())
    allowed_pool = _prepare_allowed_item_pool(itemnum, valid_keys)
    
    # Build popularity map
    popularity_map = build_popularity_map(base_ds)
    
    print(f"🔍 Starting comprehensive validation with {len(popularity_map)} items in popularity map...")

    for batch_idx, batch in enumerate(tqdm(valid_loader, desc="Valid(comprehensive diagnostics)")):
        seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat = batch
        seq = seq.to(device)
        token_type = token_type.to(device)
        user_q = model.predict(seq, seq_feat, token_type)

        B = seq.size(0)
        for b in range(B):
            valid_pos_mask = (next_token_type[b] == 1) & (pos[b] != 0)
            valid_indices = torch.nonzero(valid_pos_mask, as_tuple=False).squeeze(-1)
            if valid_indices.numel() == 0:
                continue
            t = int(valid_indices[-1].item())
            pos_id = int(pos[b, t].item())
            if pos_id == 0 or str(pos_id) not in valid_keys:
                continue

            # Limit user count
            if total_users >= max_users:
                break

            # Store sequence info for time analysis
            seq_ids = seq[b][seq[b] != 0].detach().cpu().numpy()
            seq_len = len(seq_ids)
            diagn["user_sequences"].append((batch_idx * B + b, seq_ids, seq_len))

            # Deterministic per-user negative sampler
            h = int((seq_ids.sum() * 1315423911 + pos_id * 2654435761) & 0xFFFFFFFF)
            rs_user = np.random.RandomState(20250808 ^ h)

            seen = set(map(int, seq[b][seq[b] != 0].tolist()))
            seen.add(pos_id)
            neg_ids = _deterministic_negatives(rs_user, allowed_pool, forbid_set=seen, need=need)
            if len(neg_ids) < need:
                continue

            cand_ids = [pos_id] + neg_ids
            cand_feat_list = []
            for iid in cand_ids:
                base = item_feat_dict.get(str(iid), {})
                filled = fill_missing_feat(base, iid)
                cand_feat_list.append(filled)

            item_seq = torch.tensor(cand_ids, device=device).unsqueeze(0)
            item_emb = model.feat2emb(item_seq, [np.array(cand_feat_list, dtype=object)], include_user=False).squeeze(0)
            q = user_q[b].unsqueeze(0)
            scores = torch.matmul(q, item_emb.t()).squeeze(0)

            # === CORE METRICS ===
            topk = torch.topk(scores, k=10).indices.tolist()
            hit = 1 if 0 in topk else 0
            hits_at_10 += hit
            if hit:
                pos_rank = topk.index(0)
                ndcg_at_10_sum += 1.0 / np.log2(pos_rank + 2)
                diagn["pos_contrib"][pos_rank] += 1

            # === DIAGNOSTIC CALCULATIONS ===
            pos_score = scores[0].item()
            neg_scores = scores[1:]
            max_neg = neg_scores.max().item()
            
            # Core diagnostic values
            margin = pos_score - max_neg
            diagn["margins"].append(margin)
            diagn["tau_denominators"].append(margin)
            diagn["pos_scores"].append(pos_score)
            diagn["neg_hard_scores"].append(max_neg)

            # === USER-ITEM SIMILARITY ANALYSIS ===
            user_emb = q.squeeze(0)  # [D] - user representation
            pos_item_emb = item_emb[0]  # [D] - positive item embedding
            neg_item_embs = item_emb[1:]  # [N_neg, D] - negative item embeddings
            
            # Normalize for cosine similarity
            user_emb_norm = torch.nn.functional.normalize(user_emb, dim=0)
            pos_item_norm = torch.nn.functional.normalize(pos_item_emb, dim=0)
            neg_items_norm = torch.nn.functional.normalize(neg_item_embs, dim=1)
            
            # User-positive item similarity
            user_pos_sim = torch.dot(user_emb_norm, pos_item_norm).item()
            diagn["user_pos_sims"].append(user_pos_sim)
            
            # User-negative items similarities
            user_neg_sims = torch.mv(neg_items_norm, user_emb_norm).cpu().numpy()
            diagn["user_neg_sims"].extend(user_neg_sims.tolist())
            
            # Overall user-item similarities (including positive)
            all_items_norm = torch.nn.functional.normalize(item_emb, dim=1)
            user_all_sims = torch.mv(all_items_norm, user_emb_norm).cpu().numpy()
            diagn["user_item_sims"].extend(user_all_sims.tolist())
            
            # === HARD/EASY NEGATIVE ANALYSIS ===
            # Define thresholds
            margin_threshold = 0.1  # Negatives within this margin of pos are "hard"
            hard_threshold = user_pos_sim - margin_threshold
            
            # Count hard negatives (close to positive similarity)
            hard_neg_mask = user_neg_sims >= hard_threshold
            easy_neg_mask = user_neg_sims < hard_threshold  # Simple definition: not hard
            
            diagn["hard_neg_count"] += np.sum(hard_neg_mask)
            diagn["easy_neg_count"] += np.sum(easy_neg_mask)
            diagn["total_neg_count"] += len(user_neg_sims)

            # Sharpness & MRR
            topk_vals, topk_idx = torch.topk(scores, k=10)
            topk_vals = topk_vals.tolist()
            topk_idx = topk_idx.tolist()
            
            if len(topk_vals) >= 2:
                diagn["sharpness"].append(topk_vals[0] - topk_vals[1])
            
            if 0 in topk_idx:
                rank = topk_idx.index(0)
                diagn["mrr10_sum"] += 1.0 / (rank + 1.0)

            # N_eff calculation
            with torch.no_grad():
                max_neg_t = neg_scores.max()
                lse = torch.logsumexp((neg_scores - max_neg_t) / tau_ref, dim=0)
                neff = torch.exp(lse).item()
                diagn["neff"].append(neff)

            # Diversity@10
            topk_item_ids = [cand_ids[i] for i in topk_idx]
            diagn["cov_items"].update(topk_item_ids)
            topk_embs = item_emb[topk_idx]
            e = torch.nn.functional.normalize(topk_embs, dim=1)
            sim = (e @ e.t())
            K = e.size(0)
            if K > 1:
                tri = sim[torch.triu(torch.ones(K, K, dtype=torch.bool, device=sim.device), diagonal=1)]
                avg_cos = tri.mean().item()
                diagn["diversity"].append(1.0 - avg_cos)

            # Duplicate-in-TopK
            hist_set = set(map(int, seq[b][seq[b] != 0].tolist()))
            dup = 0
            for j in topk_idx:
                iid = int(cand_ids[j])
                if j == 0:  # positive sample
                    continue
                if iid in hist_set:
                    dup += 1
            diagn["dup_in_topk"] += dup

            # User bucketing by sequence length
            if seq_len <= 5: 
                bucket = "≤5"
            elif seq_len <= 20: 
                bucket = "6–20"
            else: 
                bucket = ">20"
            diagn["len_bins"][bucket]["n"] += 1
            diagn["len_bins"][bucket]["hr"] += 1 if hit else 0
            if hit:
                diagn["len_bins"][bucket]["ndcg"] += 1.0 / np.log2(pos_rank + 2)

            # Popularity analysis
            if popularity_map:
                rec_pops = [popularity_map.get(str(iid), 0.0) for iid in topk_item_ids]
                diagn["pop_rec"].append(float(np.mean(rec_pops)))
                diagn["pop_pos"].append(float(popularity_map.get(str(pos_id), 0.0)))

            total_users += 1

            # Periodic memory cleanup
            if total_users % 50 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        if total_users >= max_users:
            break

    # === POST-PROCESSING & ANALYSIS ===
    
    # Compute μ_neg(Δt) curves based on sequence position differences
    print("🔍 Computing μ_neg(Δt) curves based on sequence positions...")
    mu_neg_dt = {}
    
    # Collect all user embeddings and position info for μ_neg analysis
    if len(diagn["user_sequences"]) > 0:
        # Re-run a subset of users to get position-based similarity analysis
        mu_neg_analysis = defaultdict(list)
        
        # Sample users for μ_neg analysis (to keep computational cost reasonable)
        analysis_users = min(100, len(diagn["user_sequences"]))
        sampled_sequences = diagn["user_sequences"][:analysis_users]
        
        for user_idx, (batch_user_id, seq_ids, seq_len) in enumerate(sampled_sequences):
            if seq_len < 3:  # Need at least 3 items for meaningful Δt analysis
                continue
                
            # Get user embedding (we need to recompute for this analysis)
            # For efficiency, we'll use a simplified approach with the current batch data
            batch_idx = batch_user_id // valid_loader.batch_size
            b_in_batch = batch_user_id % valid_loader.batch_size
            
            # Create item embeddings for this user's sequence
            valid_seq_ids = seq_ids[seq_ids != 0]  # Remove padding
            if len(valid_seq_ids) < 2:
                continue
                
            try:
                # Create features for sequence items
                seq_feat_list = []
                for iid in valid_seq_ids:
                    if str(iid) in item_feat_dict:
                        base = item_feat_dict[str(iid)]
                        filled = fill_missing_feat(base, iid)
                        seq_feat_list.append(filled)
                    else:
                        continue
                
                if len(seq_feat_list) < 2:
                    continue
                    
                # Get item embeddings for the sequence
                item_seq_tensor = torch.tensor(valid_seq_ids[:len(seq_feat_list)], device=device).unsqueeze(0)
                item_embs = model.feat2emb(item_seq_tensor, [np.array(seq_feat_list, dtype=object)], include_user=False).squeeze(0)
                
                # Normalize embeddings for cosine similarity
                item_embs_norm = torch.nn.functional.normalize(item_embs, dim=1)
                
                # Compute similarities for different Δt values
                seq_length = len(item_embs_norm)
                for dt in range(1, min(16, seq_length)):  # Δt from 1 to 15
                    similarities = []
                    for i in range(seq_length - dt):
                        sim = torch.dot(item_embs_norm[i], item_embs_norm[i + dt]).item()
                        similarities.append(sim)
                    
                    if similarities:
                        mu_neg_analysis[dt].extend(similarities)
                        
            except Exception as e:
                # Skip this user if there's any error
                continue
        
        # Compute mean similarities for each Δt
        for dt in range(1, 16):
            if dt in mu_neg_analysis and len(mu_neg_analysis[dt]) > 0:
                mu_neg_dt[f"μ_neg_Δt{dt}"] = float(np.mean(mu_neg_analysis[dt]))
                mu_neg_dt[f"μ_neg_Δt{dt}_std"] = float(np.std(mu_neg_analysis[dt]))
                mu_neg_dt[f"μ_neg_Δt{dt}_count"] = len(mu_neg_analysis[dt])
            else:
                mu_neg_dt[f"μ_neg_Δt{dt}"] = 0.0
                mu_neg_dt[f"μ_neg_Δt{dt}_std"] = 0.0
                mu_neg_dt[f"μ_neg_Δt{dt}_count"] = 0
        
        print(f"📈 μ_neg(Δt) computed for {len(mu_neg_analysis)} position differences")
    else:
        # Fallback if no sequences available
        for dt in range(1, 16):
            mu_neg_dt[f"μ_neg_Δt{dt}"] = 0.0
            mu_neg_dt[f"μ_neg_Δt{dt}_std"] = 0.0
            mu_neg_dt[f"μ_neg_Δt{dt}_count"] = 0

    # τ estimation for different percentiles
    tau_estimates = {}
    if diagn["tau_denominators"]:
        denom_arr = np.array(diagn["tau_denominators"])
        
        for p in [10, 50, 90]:
            p_val = p / 100.0
            if p_val > 0 and p_val < 1:
                c = np.log(p_val / (1 - p_val))
                # Filter out negative/zero denominators for numerical stability
                valid_denoms = denom_arr[denom_arr > 1e-6]
                if len(valid_denoms) > 0:
                    tau_p = np.median(valid_denoms) / c if c != 0 else 0.0
                    tau_estimates[f"τ*_p{p}"] = max(0.001, min(0.5, tau_p))  # Clamp to reasonable range
                else:
                    tau_estimates[f"τ*_p{p}"] = 0.07  # Fallback

    # Final metrics computation
    eps = 1e-12
    users = max(1, total_users)

    # Core metrics
    hr_accurate = (hits_at_10 / users) if users > 0 else 0.0
    ndcg_accurate = (ndcg_at_10_sum / users) if users > 0 else 0.0

    # Diagnostic metrics
    margin_arr = np.array(diagn["margins"]) if diagn["margins"] else np.array([0.0])
    sharp_arr = np.array(diagn["sharpness"]) if diagn["sharpness"] else np.array([0.0])
    neff_arr = np.array(diagn["neff"]) if diagn["neff"] else np.array([1.0])
    
    # User-Item similarity analysis
    user_item_sims_arr = np.array(diagn["user_item_sims"]) if diagn["user_item_sims"] else np.array([0.0])
    user_pos_sims_arr = np.array(diagn["user_pos_sims"]) if diagn["user_pos_sims"] else np.array([0.0])
    user_neg_sims_arr = np.array(diagn["user_neg_sims"]) if diagn["user_neg_sims"] else np.array([0.0])
    
    # Hard/Easy negative ratios
    total_negs = max(1, diagn["total_neg_count"])
    hard_neg_ratio = diagn["hard_neg_count"] / total_negs
    easy_neg_ratio = diagn["easy_neg_count"] / total_negs

    summary = {
        # Core validation metrics
        "hr_accurate": hr_accurate,
        "ndcg_accurate": ndcg_accurate,
        "mrr10": diagn["mrr10_sum"] / users,
        
        # Margin analysis
        "margin_p10": float(np.percentile(margin_arr, 10)),
        "margin_median": float(np.median(margin_arr)),
        "margin_p90": float(np.percentile(margin_arr, 90)),
        "margin_mean": float(np.mean(margin_arr)),
        
        # τ estimation
        "tau_denominator_median": float(np.median(margin_arr)),
        **tau_estimates,
        
        # μ_neg(Δt) curves
        **mu_neg_dt,
        
        # User-Item similarity analysis
        "user_item_sim_mean": float(np.mean(user_item_sims_arr)),
        "user_item_sim_std": float(np.std(user_item_sims_arr)),
        "user_pos_sim_mean": float(np.mean(user_pos_sims_arr)),
        "user_pos_sim_std": float(np.std(user_pos_sims_arr)),
        "user_neg_sim_mean": float(np.mean(user_neg_sims_arr)),
        "user_neg_sim_std": float(np.std(user_neg_sims_arr)),
        "user_pos_neg_gap": float(np.mean(user_pos_sims_arr) - np.mean(user_neg_sims_arr)),
        
        # Hard/Easy negative analysis
        "hard_neg_ratio": float(hard_neg_ratio),
        "easy_neg_ratio": float(easy_neg_ratio),
        "total_neg_samples": diagn["total_neg_count"],
        
        # Sharpness & ranking quality
        "sharpness_median": float(np.median(sharp_arr)),
        "sharpness_mean": float(np.mean(sharp_arr)),
        
        # Effective negatives
        "neff_median": float(np.median(neff_arr)),
        "neff_mean": float(np.mean(neff_arr)),
        
        # Diversity & Coverage
        "diversity_10": float(np.mean(diagn["diversity"])) if diagn["diversity"] else 0.0,
        "coverage_10": len(diagn["cov_items"]) / (len(allowed_pool) + eps),
        "dup_in_topk_avg": diagn["dup_in_topk"] / (10.0 * users + eps),
        
        # Position analysis
        "ndcg_pos1_share": diagn["pos_contrib"][0] / (hits_at_10 + eps),
        "ndcg_pos2_share": diagn["pos_contrib"][1] / (hits_at_10 + eps),
        "ndcg_pos3_share": diagn["pos_contrib"][2] / (hits_at_10 + eps),
    }

    # User bucket analysis
    for k, v in diagn["len_bins"].items():
        n = max(1, v["n"])
        summary[f"hr10_{k}"] = v["hr"] / n
        summary[f"ndcg10_{k}"] = v["ndcg"] / n
        summary[f"users_{k}"] = v["n"]

    # Popularity analysis
    if diagn["pop_rec"]:
        summary["pop_rec_mean"] = float(np.mean(diagn["pop_rec"]))
        summary["pop_pos_mean"] = float(np.mean(diagn["pop_pos"]))
        if diagn["pop_pos"]:
            summary["pop_bias"] = summary["pop_rec_mean"] / (summary["pop_pos_mean"] + eps)

    # === TENSORBOARD LOGGING ===
    if writer is not None:
        # Core metrics
        writer.add_scalar('Valid/HR10_accurate', hr_accurate, global_step)
        writer.add_scalar('Valid/NDCG10_accurate', ndcg_accurate, global_step)
        writer.add_scalar('Valid/MRR10', summary["mrr10"], global_step)
        
        # Margin analysis
        writer.add_scalar('Valid/Margin_median', summary["margin_median"], global_step)
        writer.add_scalar('Valid/Margin_p10', summary["margin_p10"], global_step)
        writer.add_scalar('Valid/Margin_p90', summary["margin_p90"], global_step)
        
        # τ estimation
        writer.add_scalar('Valid/τ_denominator_median', summary["tau_denominator_median"], global_step)
        for key in ["τ*_p10", "τ*_p50", "τ*_p90"]:
            if key in summary:
                writer.add_scalar(f'Valid/{key}', summary[key], global_step)
        
        # Quality metrics
        writer.add_scalar('Valid/Sharpness_median', summary["sharpness_median"], global_step)
        writer.add_scalar('Valid/Neff_median', summary["neff_median"], global_step)
        writer.add_scalar('Valid/Diversity10', summary["diversity_10"], global_step)
        writer.add_scalar('Valid/Coverage10', summary["coverage_10"], global_step)
        writer.add_scalar('Valid/DupInTopK_avg', summary["dup_in_topk_avg"], global_step)
        
        # Position analysis
        for i in range(1, 4):  # Top 3 positions
            writer.add_scalar(f'Valid/NDCG_Pos{i}_share', summary[f"ndcg_pos{i}_share"], global_step)
        
        # User buckets
        for bucket in ["≤5", "6–20", ">20"]:
            safe_bucket = bucket.replace("≤", "leq").replace("–", "_")
            writer.add_scalar(f'Valid/HR10_{safe_bucket}', summary[f"hr10_{bucket}"], global_step)
            writer.add_scalar(f'Valid/NDCG10_{safe_bucket}', summary[f"ndcg10_{bucket}"], global_step)
        
        # Popularity analysis
        if "pop_bias" in summary:
            writer.add_scalar('Valid/Pop_bias', summary["pop_bias"], global_step)
            writer.add_scalar('Valid/Pop_rec_mean', summary["pop_rec_mean"], global_step)
        
        # μ_neg(Δt) curves
        for dt in range(1, 16):
            mu_key = f"μ_neg_Δt{dt}"
            if mu_key in summary:
                writer.add_scalar(f'Valid/μ_neg_Δt{dt}', summary[mu_key], global_step)
            count_key = f"μ_neg_Δt{dt}_count"
            if count_key in summary:
                writer.add_scalar(f'Valid/μ_neg_Δt{dt}_count', summary[count_key], global_step)
        
        # User-Item similarity analysis
        writer.add_scalar('Valid/User_Item_sim_mean', summary["user_item_sim_mean"], global_step)
        writer.add_scalar('Valid/User_Pos_sim_mean', summary["user_pos_sim_mean"], global_step)
        writer.add_scalar('Valid/User_Neg_sim_mean', summary["user_neg_sim_mean"], global_step)
        writer.add_scalar('Valid/User_Pos_Neg_gap', summary["user_pos_neg_gap"], global_step)
        
        # Hard/Easy negative ratios
        writer.add_scalar('Valid/Hard_neg_ratio', summary["hard_neg_ratio"], global_step)
        writer.add_scalar('Valid/Easy_neg_ratio', summary["easy_neg_ratio"], global_step)

    # Print comprehensive summary
    print(f"✅ Evaluated {total_users} users")
    print(f"📊 HR@10: {hr_accurate:.6f}, NDCG@10: {ndcg_accurate:.6f}, MRR@10: {summary['mrr10']:.6f}")
    print(f"🔧 Margin P10/Med/P90: {summary['margin_p10']:.4f}/{summary['margin_median']:.4f}/{summary['margin_p90']:.4f}")
    print(f"🌡️  τ* estimates - P10: {tau_estimates.get('τ*_p10', 0):.4f}, P50: {tau_estimates.get('τ*_p50', 0):.4f}, P90: {tau_estimates.get('τ*_p90', 0):.4f}")
    print(f"📈 Sharpness: {summary['sharpness_median']:.4f}, N_eff: {summary['neff_median']:.2f}")
    print(f"🎯 Diversity@10: {summary['diversity_10']:.4f}, Coverage@10: {summary['coverage_10']:.4f}")
    
    # Print User-Item similarity analysis
    print(f"👥 User-Item similarities - Pos: {summary['user_pos_sim_mean']:.4f}±{summary['user_pos_sim_std']:.4f}, "
          f"Neg: {summary['user_neg_sim_mean']:.4f}±{summary['user_neg_sim_std']:.4f}, "
          f"Gap: {summary['user_pos_neg_gap']:.4f}")
    
    # Print Hard/Easy negative analysis
    print(f"💪 Negative samples - Hard: {summary['hard_neg_ratio']:.4f}, Easy: {summary['easy_neg_ratio']:.4f} "
          f"(total: {summary['total_neg_samples']})")
    
    # Print μ_neg(Δt) trends for first few Δt values
    mu_neg_trend = []
    for dt in range(1, 6):  # Show first 5 Δt values
        mu_key = f"μ_neg_Δt{dt}"
        if mu_key in summary:
            mu_neg_trend.append(f"Δt{dt}:{summary[mu_key]:.3f}")
    if mu_neg_trend:
        print(f"📊 μ_neg trends: {', '.join(mu_neg_trend)}")
    
    if verbose:
        print(f"[DETAILED] User buckets - ≤5: HR={summary['hr10_≤5']:.3f}/NDCG={summary['ndcg10_≤5']:.3f} ({summary['users_≤5']} users)")
        print(f"[DETAILED] User buckets - 6-20: HR={summary['hr10_6–20']:.3f}/NDCG={summary['ndcg10_6–20']:.3f} ({summary['users_6–20']} users)")  
        print(f"[DETAILED] User buckets - >20: HR={summary['hr10_>20']:.3f}/NDCG={summary['ndcg10_>20']:.3f} ({summary['users_>20']} users)")
        
        # Print detailed similarity analysis
        print(f"[DETAILED] User-Item similarity distributions:")
        print(f"  Overall: μ={summary['user_item_sim_mean']:.4f}, σ={summary['user_item_sim_std']:.4f}")
        print(f"  Positive: μ={summary['user_pos_sim_mean']:.4f}, σ={summary['user_pos_sim_std']:.4f}")
        print(f"  Negative: μ={summary['user_neg_sim_mean']:.4f}, σ={summary['user_neg_sim_std']:.4f}")
        
        # Print more detailed μ_neg analysis if available
        if any(f"μ_neg_Δt{dt}" in summary for dt in range(1, 16)):
            print("[DETAILED] μ_neg(Δt) full analysis:")
            for dt in range(1, 16):
                mu_key = f"μ_neg_Δt{dt}"
                count_key = f"μ_neg_Δt{dt}_count"
                if mu_key in summary and count_key in summary:
                    print(f"  Δt={dt}: μ={summary[mu_key]:.4f} (n={summary[count_key]})")


    # Return comprehensive results
    result_dict = {
        'bce_loss': 1,  # Placeholder for compatibility
        'hr_approx': 1,  # Placeholder for compatibility  
        'ndcg_approx': 1,  # Placeholder for compatibility
        'hr_accurate': hr_accurate,
        'ndcg_accurate': ndcg_accurate,
        **summary  # Include all diagnostic metrics
    }

    np.random.set_state(rng_state)
    return result_dict
# miaoxin added end