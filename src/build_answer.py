def build_answer(question: str, hits: List[dict]) -> Tuple[str, List[str]]:
    """
    Evidence-driven answer:
    - Extract a concise answer from the best evidence chunk (no hallucination).
    - Always return sources.
    """
    procedural_cues = ["request", "apply", "contact", "email", "within", "days", "删除", "申请", "邮箱", "天", "联系"]

    for h in hits:
        text = h["text_full"]
        low = normalize_text(text)

        if any(cue in low for cue in procedural_cues):
            # Simple "safe" summary rule: keep only sentences that mention key actions/time
            sentences = re.split(r"(?<=[\.\!\?])\s+|(?<=。)\s*", text.strip())
            keep = []
            for s in sentences:
                s_low = normalize_text(s)
                if any(k in s_low for k in ["contact", "email", "request", "within", "days", "删除", "申请", "邮箱", "天"]):
                    keep.append(s.strip())
            answer = " ".join(keep) if keep else text.strip()

            return answer, [h["source_str"]]

    return "Not found in documents. Please refine the question or provide more documents.", []
