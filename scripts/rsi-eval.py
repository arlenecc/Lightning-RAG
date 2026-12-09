#!/usr/bin/env python3
# RSI 四层评估脚本：从 RSI 工作区账本离线评估 self-improvement 是否真的有效。
#
# 用法：python3 scripts/rsi-eval.py [--root <RSI目录>] [--days N]
#   --root  RSI 工作区根（默认 ~/Library/Application Support/Lightning-RAG/RSI）
#   --days  只统计最近 N 天的用户会话（L4），默认全部
#
# 四层指标（对应评估框架）：
#   L1 循环健康度 —— 每周期报告：签名/提案/过门/合并/回滚，识别空转与高回滚
#   L2 探针判别力 —— 轨迹通过率；holdout 对照检测"背探针"过拟合
#   L3 改进真实性 —— 失败签名跨周期复发、回验回滚率
#   L4 真实价值   —— 用户会话工具失败率（北极星），按 lineage 版本分段对照
#
# 只读账本，不写任何文件；纯标准库，无外部依赖。
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta

DEFAULT_ROOT = os.path.expanduser(
    "~/Library/Application Support/Lightning-RAG/RSI")


def read_jsonl(path):
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        pass
    return out


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def fmt_pct(x):
    return f"{x * 100:.1f}%"


# ────────────────────────────────────────────────────────────────
# L1 循环健康度
# ────────────────────────────────────────────────────────────────

def layer1(root):
    print("=" * 62)
    print("L1 循环健康度（每周期产出）")
    print("=" * 62)
    reports = []
    for f in sorted(glob.glob(os.path.join(root, "reports", "cycle_*.json"))):
        r = read_json(f)
        if r:
            reports.append(r)
    if not reports:
        print("  （无周期报告 —— RSI 尚未运行过任何周期）")
        return []
    print(f"  {'周期':>4} {'探针':>4} {'签名':>4} {'提案':>4} {'过门':>4} "
          f"{'合并':>4} {'回滚':>4} {'中断':>4}  违规")
    for r in reports:
        viol = len(r.get("violations", []))
        print(f"  {r['cycle']:>4} {r.get('probesRun', 0):>4} "
              f"{r.get('signaturesMined', 0):>4} {r.get('proposals', 0):>4} "
              f"{r.get('passedValidity', 0):>4} {r.get('accepted', 0):>4} "
              f"{r.get('rolledBack', 0):>4} "
              f"{'是' if r.get('interrupted') else '否':>4}  {viol}")
    idle = [r for r in reports if r.get("proposals", 0) == 0
            and not r.get("interrupted")]
    total_accepted = sum(r.get("accepted", 0) for r in reports)
    total_rolled = sum(r.get("rolledBack", 0) for r in reports)
    if total_accepted == 0:
        print("  ⚠ 空转：尚无任何提案被合并。灰度未开（canary）或挖掘/提案环节无产出，"
              "RSI 处于'只体检不手术'状态，无法评估有效性。")
    elif total_rolled > total_accepted / 2:
        print(f"  ⚠ 高回滚：合并 {total_accepted} 次，回滚 {total_rolled} 次"
              f"（{fmt_pct(total_rolled / total_accepted)}）——提案质量差或预测机制失真。")
    else:
        print(f"  ✓ 正常：累计合并 {total_accepted} 个提案，回滚 {total_rolled} 个。")
    return reports


# ────────────────────────────────────────────────────────────────
# L2 探针判别力
# ────────────────────────────────────────────────────────────────

def layer2(root):
    print()
    print("=" * 62)
    print("L2 探针判别力（轨迹通过率 + holdout 背探针检测）")
    print("=" * 62)
    files = sorted(glob.glob(os.path.join(root, "ledger", "trajectories", "*.jsonl")))
    if not files:
        print("  （无轨迹落盘 —— 轨迹持久化缺口未修复或尚未跑过探针）")
        return
    registry = read_json(os.path.join(root, "ledger", "probe_registry.json")) or []
    holdout = {p.get("probeId"): p.get("holdout", False) for p in registry}

    per_probe = defaultdict(lambda: [0, 0, 0.0, 0])  # n, passed, score_sum, timeouts
    for f in files:
        for t in read_jsonl(f):
            a = per_probe[t.get("probeId", "?")]
            a[0] += 1
            check = t.get("check", {})
            a[1] += 1 if check.get("passed") else 0
            a[2] += check.get("score", 0.0)
            if (t.get("terminalState", {}) or {}).get("exit") in (
                    "timed_out", "budget_exhausted"):
                a[3] += 1

    print(f"  {'探针':<12} {'tier':>8} {'次数':>4} {'通过率':>8} {'均分':>6} {'超时':>4}")
    seen_scores, hold_scores = [], []
    total_timeouts = 0
    for pid in sorted(per_probe):
        n, passed, ssum, timeouts = per_probe[pid]
        total_timeouts += timeouts
        is_hold = holdout.get(pid, False)
        (hold_scores if is_hold else seen_scores).append(ssum / n)
        tier = "holdout" if is_hold else "seen"
        flag = " ⚠恒过" if passed == n else (" ⚠恒挂" if passed == 0 else "")
        print(f"  {pid:<12} {tier:>8} {n:>4} {fmt_pct(passed / n):>8} "
              f"{ssum / n:>6.2f} {timeouts:>4}{flag}")
    total_runs = sum(v[0] for v in per_probe.values())
    if total_runs and total_timeouts / total_runs > 0.2:
        print(f"\n  ⚠ 超时占比 {fmt_pct(total_timeouts / total_runs)}：探针预算相对"
              "本机模型过紧，基线会被超时压平、改进无法体现。"
              "可调大 RSI config.json 的 probes.budgetScale（默认 2.0）。")

    if seen_scores and hold_scores:
        seen_mean = sum(seen_scores) / len(seen_scores)
        hold_mean = sum(hold_scores) / len(hold_scores)
        gap = seen_mean - hold_mean
        print(f"\n  seen 均分 {seen_mean:.2f} vs holdout 均分 {hold_mean:.2f}"
              f"（差 {gap:+.2f}）")
        if gap > 0.3:
            print("  ⚠ 疑似背探针：seen 明显高于 holdout —— 改进可能过拟合考卷。")
        elif gap < -0.3:
            print("  ⚠ 反向差异：holdout 明显高于 seen —— 定向探针偏难或已失效，"
                  "检查定向探针质量。")
        else:
            print("  ✓ holdout 与 seen 表现接近，未见明显过拟合。")
    constant = [pid for pid, (n, p, _, _) in per_probe.items()
                if n >= 3 and p in (0, n)]
    if constant:
        print(f"  ⚠ 需校准（恒过/恒挂，判别力为 0）：{', '.join(sorted(constant))}")


# ────────────────────────────────────────────────────────────────
# L3 改进真实性
# ────────────────────────────────────────────────────────────────

def layer3(root):
    print()
    print("=" * 62)
    print("L3 改进真实性（失败签名复发 + 回验）")
    print("=" * 62)
    by_cycle = {}
    for f in sorted(glob.glob(os.path.join(root, "signatures", "signatures_cycle_*.json"))):
        sigs = read_json(f) or []
        cycle = int(f.rsplit("_", 1)[1].split(".")[0])
        by_cycle[cycle] = sigs
    if not by_cycle:
        print("  （无失败签名落盘 —— 挖掘器未产出或尚未运行）")
        return
    first_seen = {}
    recur = []
    for cycle in sorted(by_cycle):
        for s in by_cycle[cycle]:
            sid = s.get("signatureId")
            if sid in first_seen:
                recur.append((sid, first_seen[sid], cycle))
            else:
                first_seen[sid] = cycle
    print(f"  签名总数 {sum(len(v) for v in by_cycle.values())}，"
          f"跨周期复发 {len(recur)} 个")
    for sid, c1, c2 in recur[:10]:
        print(f"    {sid}: 周期 {c1} 首现 → 周期 {c2} 复发（提案未兑现该弱点）")
    if len(recur) > len(first_seen) / 2 and len(first_seen) >= 3:
        print("  ⚠ 复发率过半：提案对已识别弱点的修复命中率低。")
    else:
        print("  ✓ 复发率可接受（或样本尚少）。")


# ────────────────────────────────────────────────────────────────
# L4 真实价值（北极星）
# ────────────────────────────────────────────────────────────────

def layer4(root, days):
    print()
    print("=" * 62)
    print("L4 真实价值（用户会话工具失败率 —— 北极星指标）")
    print("=" * 62)
    files = sorted(glob.glob(os.path.join(root, "ledger", "toolcalls", "*.jsonl")))
    if not files:
        print("  （无工具调用账本）")
        return
    records = []
    for f in files:
        for r in read_jsonl(f):
            if r.get("sessionKind") == "probe":
                continue
            records.append(r)
    cutoff = None
    if days:
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S")
        records = [r for r in records if (r.get("ts") or "") >= cutoff]
    if not records:
        print("  （所选时间范围内无用户会话记录）")
        return

    # 按日趋势
    per_day = defaultdict(lambda: [0, 0])
    for r in records:
        day = (r.get("ts") or "")[:10]
        per_day[day][0] += 1
        if not r.get("success", True):
            per_day[day][1] += 1
    print(f"  {'日期':<12} {'调用':>6} {'失败':>6} {'失败率':>8}")
    total = failed = 0
    for day in sorted(per_day):
        n, f = per_day[day]
        total += n
        failed += f
        print(f"  {day:<12} {n:>6} {f:>6} {fmt_pct(f / n):>8}")
    print(f"  {'合计':<12} {total:>6} {failed:>6} {fmt_pct(failed / total):>8}")

    # 失败归因 top
    kinds = defaultdict(lambda: [0, 0])
    for r in records:
        key = r.get("errorKind") or r.get("name") or "?"
        kinds[key][0] += 1
        if not r.get("success", True):
            kinds[key][1] += 1
    top = sorted(kinds.items(), key=lambda kv: -kv[1][1])[:6]
    print("\n  失败集中度（工具/errorKind：失败/总数）：")
    for k, (n, f) in top:
        if f:
            print(f"    {k}: {f}/{n}")

    # 按 lineage 版本分段对照（归因：合并前 vs 每次合并后）
    history = read_jsonl(os.path.join(root, "lineage", "history.jsonl"))
    merges = [h for h in history if h.get("decision") == "accepted"
              and h.get("appliedProposals")]
    if merges:
        print("\n  按 lineage 版本分段（RSI 合并点前后的用户失败率对照）：")
        # 分段边界：None（最早）→ 各合并时间戳，闭区间相邻边界
        bounds = [None] + [h.get("timestamp") for h in merges]
        for i, ts in enumerate(bounds):
            label = "合并前" if ts is None else f"{merges[i - 1]['version'][:8]} 后"
            lo = ts
            hi = bounds[i + 1] if i + 1 < len(bounds) else None
            seg = []
            for r in records:
                t = r.get("ts") or ""
                if lo is not None and t < lo:
                    continue
                if hi is not None and t >= hi:
                    continue
                seg.append(r)
            if seg:
                f = sum(1 for r in seg if not r.get("success", True))
                print(f"    {label}: {f}/{len(seg)} = {fmt_pct(f / len(seg))}")
    if failed / total > 0.15:
        print("  ⚠ 用户失败率 >15%：改善空间大，是 RSI 最应该瞄准的信号。")


def main():
    ap = argparse.ArgumentParser(description="RSI 四层评估")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--days", type=int, default=0)
    args = ap.parse_args()
    root = os.path.expanduser(args.root)
    if not os.path.isdir(root):
        print(f"RSI 工作区不存在：{root}", file=sys.stderr)
        sys.exit(1)
    print(f"RSI 工作区：{root}\n")
    reports = layer1(root)
    layer2(root)
    layer3(root)
    layer4(root, args.days)
    print()
    print("=" * 62)
    print("结论提示")
    print("=" * 62)
    if not reports:
        print("  尚无周期数据。开灰度跑几个周期后再评估。")
    elif all(r.get("accepted", 0) == 0 for r in reports):
        print("  当前结论：无法判定有效性（RSI 尚未产出并合并任何改进）。")
        print("  建议：1) 确认灰度开关；2) 检查挖掘器为何 0 签名；3) 评估 L4 失败"
              "集中项是否可被探针覆盖。")
    else:
        print("  已有合并产出。重点观察：holdout 是否同步提升（L2）、签名复发率"
              "（L3）、以及用户失败率是否随版本下降（L4）。")


if __name__ == "__main__":
    main()
