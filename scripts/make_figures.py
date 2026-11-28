import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["figure.dpi"] = 200
rcParams["savefig.dpi"] = 220

# 包根目录：scripts/ 的上一级，保证解压到任意路径都能找到日志和结果
PKG = Path(__file__).resolve().parent.parent
ART = PKG
OUT = PKG / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_C = "#9AA3B2"
VAL_C = "#2F6BFF"
ACCENT = "#D97706"


def parse_log(path):
    steps, train, val = [], [], []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"step\s+(\d+):\s+train loss\s+([0-9.]+),\s+val loss\s+([0-9.]+)", line)
        if m:
            steps.append(int(m.group(1)))
            train.append(float(m.group(2)))
            val.append(float(m.group(3)))
    return steps, train, val


def curve_panel(ax, log, title, color=VAL_C):
    steps, train, val = parse_log(log)
    ax.plot(steps, train, color=TRAIN_C, lw=1.2, label="训练 loss")
    ax.plot(steps, val, color=color, lw=1.8, marker="o", ms=3.5, label="验证 loss")
    best_i = min(range(len(val)), key=lambda i: val[i])
    ax.scatter([steps[best_i]], [val[best_i]], color=color, s=36, zorder=5)
    ax.annotate(f"best {val[best_i]:.4f} @ {steps[best_i]}",
                xy=(steps[best_i], val[best_i]), xytext=(8, 16),
                textcoords="offset points", fontsize=8, color=color)
    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel("训练步数", fontsize=9)
    ax.set_ylabel("交叉熵 loss", fontsize=9)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8, frameon=False)


def fig_char_curves():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), sharey=True)
    curve_panel(axes[0], ART / "logs" / "char_6l_best.log", "6 层字符模型")
    curve_panel(axes[1], ART / "logs" / "char_4l_best.log", "4 层字符模型", ACCENT)
    fig.tight_layout()
    fig.savefig(OUT / "fig_char_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig_char_test():
    with open(ART / "results" / "char_6l_eval.json", encoding="utf-8") as f:
        six = json.load(f)
    with open(ART / "results" / "char_4l_eval.json", encoding="utf-8") as f:
        four = json.load(f)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0))
    ax = axes[0]
    names = ["6 层\n10.75M", "4 层\n7.20M"]
    vals = [six["metrics"]["test"]["perplexity"], four["metrics"]["test"]["perplexity"]]
    bars = ax.bar(names, vals, color=[VAL_C, ACCENT], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("test perplexity", fontsize=9)
    ax.set_title("字符模型测试集 PPL（同一 test.bin）", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)

    with open(ART / "results" / "sft_eval_answer.json", encoding="utf-8") as f:
        ans = json.load(f)
    with open(ART / "results" / "sft_eval_full.json", encoding="utf-8") as f:
        full = json.load(f)
    ax = axes[1]
    labels = ["回答 token", "全文本 token"]
    x = range(len(labels))
    w = 0.36
    a_vals = [ans["answer_ppl"], ans["full_ppl"]]
    f_vals = [full["answer_ppl"], full["full_ppl"]]
    b1 = ax.bar([i - w / 2 for i in x], a_vals, width=w, color=VAL_C, label="只训回答 loss")
    b2 = ax.bar([i + w / 2 for i in x], f_vals, width=w, color=ACCENT, label="全文本 loss")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2,
                    f"{b.get_height():.2f}", ha="center", fontsize=8)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("验证集 perplexity", fontsize=9)
    ax.set_title("SFT 受控对照：统一验证口径", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "fig_char_test_and_sft.png", bbox_inches="tight")
    plt.close(fig)


def fig_355m_pretrain():
    """按日志展示 355M 中断前与续训的训练 loss，以及已有验证点。"""
    log = ART / "logs" / "train_medium.log"
    training = {}
    evaluation = {}
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"iter (\d+): loss ([0-9.]+),", line)
        if m:
            training[int(m.group(1))] = float(m.group(2))
            continue
        m = re.match(r"step (\d+): train loss ([0-9.]+), val loss ([0-9.]+)", line)
        if m:
            evaluation[int(m.group(1))] = float(m.group(3))

    resumed = {}
    wrapup = ART / "logs" / "train_wrapup.log"
    for line in wrapup.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("=== PRETRAIN EXIT"):
            break
        m = re.match(r"iter (\d+): loss ([0-9.]+),", line)
        if m:
            resumed[int(m.group(1))] = float(m.group(2))

    it_steps, it_loss = zip(*sorted(training.items()))
    resumed_steps, resumed_loss = zip(*sorted(resumed.items()))
    ev_steps, ev_val = zip(*sorted(evaluation.items()))

    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.plot(it_steps, it_loss, color=TRAIN_C, lw=0.6, label="中断前训练 loss（单步）")
    ax.plot(resumed_steps, resumed_loss, color=ACCENT, lw=0.8, label="恢复后训练 loss（单步）")
    ax.plot(ev_steps, ev_val, color=VAL_C, lw=1.8, marker="o", ms=4, label="验证 loss（每 2000 步）")
    for s, v in zip(ev_steps, ev_val):
        ax.annotate(f"{v:.4f}", xy=(s, v), xytext=(4, 8), textcoords="offset points",
                    fontsize=8, color=VAL_C)
    ax.set_xlabel("训练步数", fontsize=9)
    ax.set_ylabel("交叉熵 loss", fontsize=9)
    ax.set_title("355M 预训练：训练与验证 loss（原始日志）", fontsize=10.5)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_355m_pretrain_regen.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_char_curves()
    fig_char_test()
    fig_355m_pretrain()
    print("figures written to", OUT)
