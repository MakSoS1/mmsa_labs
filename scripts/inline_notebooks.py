"""Inline all helper code from analysis/*.py directly into Lab1, Lab2, and Lab3 notebooks
so every notebook is 100% self-contained (zero local module imports) and runnable with just
ai_human_academic_raw.csv and split_indices.npz."""
from pathlib import Path
import re
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def strip_module_imports(src: str, extra_strip=()) -> str:
    lines = []
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("from analysis") or s.startswith("from .") or s.startswith("import analysis"):
            continue
        if any(s.startswith(p) for p in extra_strip):
            continue
        # Remove inner `from analysis.network import ...` inside StudyModel
        if "from analysis.network import" in line:
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def make_core_block() -> str:
    src = (ROOT / "analysis/core.py").read_text(encoding="utf-8")
    src = strip_module_imports(src)
    # Replace ROOT = Path(__file__).resolve().parents[1] with cwd-based root + flexible data lookup
    src = src.replace(
        "ROOT = Path(__file__).resolve().parents[1]",
        "ROOT = Path.cwd()",
    )
    old_load = """def load_data():
    d = pd.read_csv(ROOT/'data/ai_human_academic_raw.csv')
    s = np.load(ROOT/'data/split_indices.npz')
    tr, te = d.iloc[s['train_idx']].copy(), d.iloc[s['test_idx']].copy()
    assert not set(tr.doc_id) & set(te.doc_id)
    assert d.doc_id.is_unique and len(te) == 390
    return d, tr, te"""
    new_load = """def _find_data_file(filename):
    for cand in [ROOT / 'data' / filename, ROOT / filename, ROOT.parent / 'data' / filename]:
        if cand.exists():
            return cand
    raise FileNotFoundError(f'Could not locate {filename} in ./data/ or ./')

def load_data():
    d = pd.read_csv(_find_data_file('ai_human_academic_raw.csv'))
    s = np.load(_find_data_file('split_indices.npz'))
    tr, te = d.iloc[s['train_idx']].copy(), d.iloc[s['test_idx']].copy()
    assert not set(tr.doc_id) & set(te.doc_id)
    assert d.doc_id.is_unique and len(te) == 390
    return d, tr, te"""
    assert old_load in src, "load_data block not found"
    src = src.replace(old_load, new_load)
    return src


def make_plots_block() -> str:
    src = (ROOT / "analysis/plots.py").read_text(encoding="utf-8")
    return strip_module_imports(src)


def make_network_block() -> str:
    src = (ROOT / "analysis/network.py").read_text(encoding="utf-8")
    return strip_module_imports(src)


def make_inference_block() -> str:
    src = (ROOT / "analysis/inference.py").read_text(encoding="utf-8")
    return strip_module_imports(src)


def make_interpretation_block() -> str:
    src = (ROOT / "analysis/interpretation.py").read_text(encoding="utf-8")
    return strip_module_imports(src)


def inline_notebook(nb_name: str, helper_blocks: list[tuple[str, str]]):
    p = ROOT / nb_name
    nb = nbf.read(p, as_version=4)

    # Clean every code cell of `from analysis... import ...`
    for cell in nb.cells:
        if cell.cell_type == "code":
            cleaned_lines = [
                ln for ln in cell.source.splitlines()
                if not re.match(r"^\s*(from\s+analysis\b|import\s+analysis\b)", ln)
            ]
            cell.source = "\n".join(cleaned_lines)

    # Also clean stale "source JSONL files are absent" wording in Lab 1 & Lab 3 markdown
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            cell.source = cell.source.replace(
                "Corpus origins and generator names are supplied metadata, not independently verified: source JSONL files are absent.",
                "Source labels cover pre-LLM human works (604 CyberLeninka articles, 325 university law theses) and three local LLM generators (400 GigaChat 3.1, 400 YandexGPT 5 Lite, 220 Qwen 3.8); raw JSONL corpora are stored locally and excluded from git due to size.",
            )
            cell.source = cell.source.replace(
                "The already-inspected holdout and unverified raw corpus provenance limit confirmatory claims.",
                "The already-inspected holdout and single-class source structure limit confirmatory claims.",
            )

    # Insert self-contained helper cells right after cell 0 (title markdown)
    insert_cells = []
    for heading, code_src in helper_blocks:
        insert_cells.append(nbf.v4.new_markdown_cell(heading))
        insert_cells.append(nbf.v4.new_code_cell(code_src))

    nb.cells = [nb.cells[0]] + insert_cells + nb.cells[1:]
    nbf.write(nb, p)
    print(f"Inlined {len(helper_blocks)} self-contained code block(s) into {nb_name}")


if __name__ == "__main__":
    core_src = make_core_block()
    plots_src = make_plots_block()
    net_src = make_network_block()
    inf_src = make_inference_block()
    interp_src = make_interpretation_block()

    inline_notebook("Lab1_Univariate.ipynb", [
        ("## Self-contained pipeline & plotting implementation\nAll preprocessing, fold-local cross-validation, metrics, and visualization routines are defined directly in this notebook.",
         core_src + "\n\n" + plots_src),
    ])
    inline_notebook("Lab2_Multivariate.ipynb", [
        ("## Self-contained pipeline, Bayesian network & plotting implementation\nAll preprocessing, multivariate feature engineering, Bayesian network learning/augmentation, and plotting routines are defined directly in this notebook.",
         core_src + "\n\n" + net_src + "\n\n" + plots_src),
    ])
    inline_notebook("Lab3_Evaluation.ipynb", [
        ("## Self-contained evaluation, statistical tests & Laplace Bayesian evidence implementation\nAll model definitions, Friedman/Nemenyi/Wilcoxon/t-test/McNemar/bootstrap routines, Laplace marginal-likelihood integration, and source-transfer checks are defined directly in this notebook.",
         core_src + "\n\n" + plots_src + "\n\n" + inf_src + "\n\n" + interp_src),
    ])
