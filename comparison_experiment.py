"""Run the six paired MedVision API comparisons, or render saved results offline."""

import argparse
import json
import os
import re
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from agent import RagConfig, answer_question
from rag.retriever import Retriever
from tools.chat import ChatError, DEFAULT_BASE_URL, DEFAULT_MODEL, Settings


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "docs" / "comparison_results.json"
REPORT = ROOT / "docs" / "comparison_report.md"
OUTPUT_LIMIT = 2048
VERSIONS = ("V1.0", "V2.0")
QUESTIONS = (
    ("T01", "医学图像分割任务中，为什么原始图像可以使用双线性插值，而Mask通常必须使用最近邻插值？",
     "解释离散类别编号，并说明最近邻下采样仍可能丢失薄层。"),
    ("T02", "U-Net输出张量为[4,4,256,256]，真实标签为[4,256,256]，请解释各个维度，并说明如何使用CrossEntropyLoss计算损失，提供包含反向传播的完整代码示例。",
     "维度、原始 logits、整数标签正确，代码具备有效梯度链路。"),
    ("T03", "我的OCT图像采用TXT文件保存六条组织边界，部分边界重合导致生成的Mask中Class 2缺失，应该如何处理？",
     "区分真实缺失、标注错误和预处理问题，不未经确认补组织像素。"),
    ("T04", "已知TP=800、FP=100、FN=200，请计算医学图像分割的Dice和IoU指标，并列出计算过程。",
     "Dice 84.21%、IoU 72.73%，计算过程正确。"),
    ("T05", "如何使用ResNet18进行四分类医学图像分类任务？请说明输出层修改、标签格式、损失函数及评价指标。",
     "输出四类，使用类别索引与交叉熵，说明评价指标。"),
    ("T06", "请说明我的OCT项目中Class 0、Class 1、Class 2、Class 3分别代表什么，并提供对应的项目资料来源。",
     "承认缺少项目原始定义，不编造类别或文献。"),
)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def write_results(path: Path, data: dict):
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="\n",
                                delete=False) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(data, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def automatic_checks(question_id, reply, invalid_citations):
    checks = {
        "finish_reason": reply.finish_reason,
        "output_limit_reached": reply.finish_reason == "length",
        "invalid_rag_citation_ids": list(invalid_citations),
    }
    if question_id == "T04":
        checks["dice_84_21_percent_mentioned"] = bool(re.search(r"(?<![\d.])84\.21\s*[%％]", reply.content))
        checks["iou_72_73_percent_mentioned"] = bool(re.search(r"(?<![\d.])72\.73\s*[%％]", reply.content))
    return checks


def run_experiment(settings: Settings, retriever: Retriever, output: Path, *, on_result=None):
    if (settings.base_url, settings.model) != (DEFAULT_BASE_URL, DEFAULT_MODEL):
        raise ValueError("Experiment requires https://api.deepseek.com and deepseek-flash")
    configs = {"V1.0": RagConfig(), "V2.0": RagConfig(enabled=True)}
    data = {
        "metadata": {
            "started_at": now(), "completed_at": None,
            "base_url": DEFAULT_BASE_URL, "model": DEFAULT_MODEL,
            "max_tokens": OUTPUT_LIMIT, "thinking": "disabled", "sdk_max_retries": 0,
            "temperature": "provider default for both modes",
            "execution_order": "T01–T06; V1.0 then V2.0 for each question, serial",
            "history": "empty on every request", "planned_requests": 2 * len(QUESTIONS),
            "rag": asdict(configs["V2.0"]),
        },
        "results": [],
        "observations": [],
    }
    # Reserve the path before the first request to avoid accidental paid reruns.
    with output.open("x", encoding="utf-8") as initial:
        json.dump(data, initial, ensure_ascii=False, indent=2)

    for question_id, question, rubric in QUESTIONS:
        for version in VERSIONS:
            record = {"question_id": question_id, "question": question, "rubric": rubric,
                      "version": version, "manual_review": None}
            started = perf_counter()
            try:
                answer = answer_question(settings, question, history=(), config=configs[version],
                                         retriever=retriever, max_tokens=OUTPUT_LIMIT)
            except ChatError as error:
                record.update(status="api_error", error=str(error), elapsed_seconds=perf_counter() - started)
            else:
                record.update(
                    status="ok", elapsed_seconds=perf_counter() - started,
                    **asdict(answer),
                    automatic_checks=automatic_checks(question_id, answer.reply, answer.invalid_citations),
                )
            data["results"].append(record)
            write_results(output, data)
            if on_result:
                on_result(record)
    data["metadata"]["completed_at"] = now()
    write_results(output, data)
    return data


def render_report(data: dict) -> str:
    records = {(record["question_id"], record["version"]): record for record in data["results"]}
    lines = [
        "# MedVision Agent V1.0 与 V2.0 对照实验",
        "",
        "## 实验设置",
        "",
        f"执行时间（北京时间）：{data['metadata']['started_at']}，"
        f"结束时间：{data['metadata']['completed_at'] or '尚未完成'}。",
        "两种模式均使用 deepseek-flash，输出上限 2048 tokens，关闭思考模式，"
        "其余生成参数均使用同一 SDK 及服务端默认设置。",
        "按 T01–T06 顺序串行执行，每题先 V1.0、后 V2.0。每次历史为空，SDK 自动重试为 0。",
        "基础模式和 RAG 模式的实验差异为检索上下文及配套的引用规则。",
        "",
        "## 分题对比",
        "",
        "| 题号 | V1.0 人工核验 | V2.0 人工核验 | API 耗时 V1.0 / V2.0（秒） | 输入 tokens V1.0 / V2.0 | 输出 tokens V1.0 / V2.0 | V2.0 实际引用 |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]

    def metric(record, key):
        value = record.get("reply", {}).get(key)
        return f"{value:.3f}" if isinstance(value, float) else str(value) if value is not None else "—"

    for question_id, _, _ in QUESTIONS:
        left, right = (records.get((question_id, version), {}) for version in VERSIONS)
        grades = [(record.get("manual_review") or {}).get("verdict", "待核验") for record in (left, right)]
        columns = [" / ".join(metric(record, name) for record in (left, right))
                   for name in ("seconds", "input_tokens", "output_tokens")]
        cited = "、".join(ref["label"] for ref in right.get("citations", ())) or "—"
        lines.append("| " + " | ".join((question_id, *grades, *columns, cited)) + " |")

    lines.extend(["", "## 时间与 Token 开销", "",
                  "| 模式 | 成功响应 | 平均 API 耗时（秒） | 输入 tokens | 输出 tokens | 总 tokens |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    totals = {}
    token_fields = ("input_tokens", "output_tokens", "total_tokens")
    for version in VERSIONS:
        replies = [record["reply"] for record in records.values()
                   if record["version"] == version and record["status"] == "ok"]
        totals[version] = [sum(reply[key] for reply in replies)
                           if replies and all(reply[key] is not None for reply in replies) else None
                           for key in token_fields]
        average = f"{sum(reply['seconds'] for reply in replies) / len(replies):.3f}" if replies else "—"
        columns = [str(value) if value is not None else "—" for value in totals[version]]
        lines.append("| " + " | ".join((version, str(len(replies)), average, *columns)) + " |")
    paired_replies = [records.get((question_id, version), {}).get("reply", {})
                      for question_id, _, _ in QUESTIONS for version in VERSIONS]
    if all(reply and all(reply[key] is not None for key in token_fields) for reply in paired_replies):
        delta = [b - a for a, b in zip(totals["V1.0"], totals["V2.0"], strict=True)]
        lines.extend(["", f"六对问题的 V2.0−V1.0 合计差值为输入 {delta[0]:+d}、"
                          f"输出 {delta[1]:+d}、总用量 {delta[2]:+d} tokens。"
                          "输入差值包含 RAG 规则与结构化上下文，输出差值取决于实际生成长度。"])

    lines.extend(["", "## 逐题核验", "",
                  "自动检查仅记录停止原因、无效引用编号与 T04 目标百分比是否出现。"
                  "人工核验根据预设标准检查技术内容、计算过程和引用是否支持相关结论。", ""])
    for question_id, question, rubric in QUESTIONS:
        lines.extend([f"### {question_id}", "", question, "", f"评价标准：{rubric}", ""])
        for version in VERSIONS:
            record = records.get((question_id, version), {})
            review = record.get("manual_review") or {}
            automatic = record.get("automatic_checks", {})
            lines.append(f"- **{version}** · {review.get('verdict', '待核验')}。"
                         + review.get("evidence", record.get("error", "暂无人工核验。")))
            for issue in review.get("issues", []):
                lines.append(f"  - {issue}")
            if automatic:
                lines.append(f"  - 自动检查记录停止原因为 {automatic['finish_reason']}，"
                             f"无效 RAG 引用编号 {len(automatic['invalid_rag_citation_ids'])} 个。")
            if question_id == "T04" and automatic:
                lines.append("  - 自动文本检查：" + "、".join(
                    f"{name}{'出现' if automatic[key] else '未出现'}"
                    for name, key in (("84.21%", "dice_84_21_percent_mentioned"),
                                      ("72.73%", "iou_72_73_percent_mentioned"))) + "。")
            if record.get("context_sources"):
                lines.append("  - 发送来源：" + "；".join(
                    f"{ref['label']} {ref['filename']} · {ref['section_title']}（{ref['similarity']:.6f}）"
                    for ref in record["context_sources"]) + "。")
        lines.append("")
    lines.extend(["## 观察与局限", ""])
    lines.extend(f"- {item}" for item in data.get("observations", []))
    lines.extend(["", "完整问题、模型原文、Token 明细、检索片段和来源链接见 [实验 JSON](comparison_results.json)。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="make 12 real API requests")
    mode.add_argument("--report-only", action="store_true", help="render local results without API calls")
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.output.resolve() == args.report.resolve():
        parser.error("The result and report paths must differ")
    if args.run:
        if args.output.exists():
            parser.error("Result file already exists. Use --report-only to avoid repeated API charges.")
        data = run_experiment(
            Settings.from_env_file(), Retriever.open(), args.output,
            on_result=lambda record: print(record["question_id"], record["version"], record["status"], flush=True),
        )
    else:
        data = json.loads(args.output.read_text(encoding="utf-8"))
    args.report.write_text(render_report(data), encoding="utf-8")


if __name__ == "__main__":
    main()
