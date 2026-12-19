"""Count adjacent segment pairs that touch exactly inside the 108 selection chunks (ambiguity of junction times)."""
import json
from pathlib import Path
from vtubeclip.config import load_config
from vtubeclip.highlights import HighlightResponse, chunk_highlight_segments
from vtubeclip.llm import payload_budget, read_prompt
from vtubeclip.schemas import Transcript

def recorded_budget() -> int:
    """Chunk budget recorded by the ablation run (the selection prompt has since changed to v6,
    so recomputing the budget from the current prompt would build different chunks)."""
    import json as _json
    from pathlib import Path as _Path
    here = _Path(__file__).resolve().parent
    budgets = {_json.loads((here / r / "meta.json").read_text(encoding="utf-8"))["budget_tokens"]
               for r in ("run_qwen3_4b", "run_qwen3_8b")}
    assert len(budgets) == 1, budgets
    return budgets.pop()

cfg = load_config("research")
t = Transcript.model_validate_json(Path(r"<PROJECT_ROOT>\outputs\video_e5d8005471cdccc8_850a0554\transcript.json").read_text(encoding="utf-8"))
chunks = chunk_highlight_segments(t.segments, recorded_budget(), cfg.highlight, overlap=3)
pairs = sum(len(c) - 1 for c in chunks)
touch = sum(1 for c in chunks for a, b in zip(c, c[1:]) if abs(b.start_s - a.end_s) < 1e-6)
whole = sum(1 for a, b in zip(t.segments, t.segments[1:]) if abs(b.start_s - a.end_s) < 1e-6)
out = {"chunks": len(chunks), "adjacent_pairs_in_chunks": pairs, "touching_pairs_in_chunks": touch,
       "touching_share_in_chunks": touch / pairs, "touching_pairs_whole_transcript": whole,
       "adjacent_pairs_whole_transcript": len(t.segments) - 1}
Path(__file__).with_name("junctions.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(out)
