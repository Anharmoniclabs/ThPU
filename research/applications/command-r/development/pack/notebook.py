from pathlib import Path
import base64, hashlib, io, json, textwrap, zipfile
from uuid import uuid4

source = Path(__file__).resolve().parents[1]
dest = source.parent / 'output'
dest.mkdir(exist_ok=True)
archive = io.BytesIO()
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for folder in ('tile','graph','kernel','run','chat'):
        for f in sorted((source/folder).rglob('*')):
            if f.is_file() and f.suffix in {'.sv','.cpp','.h','.py','.json'} and not f.name.startswith('test_'):
                info=zipfile.ZipInfo(f.relative_to(source).as_posix(),date_time=(2026,1,1,0,0,0))
                info.compress_type=zipfile.ZIP_DEFLATED
                z.writestr(info, f.read_bytes())
data = archive.getvalue()
packed = '\n'.join(textwrap.wrap(base64.b64encode(data).decode(),width=112))
note = dict(nbformat=4, nbformat_minor=5, metadata={},cells=[])
note["metadata"].update(kernelspec={'display_name':'Python 3','language':'python','name':'python3'},colab={'name':'ThPU_CommandR_Heterogeneous_Inference.ipynb'})
intro = """# Generate text with Command‑R 35B and the AnharmonicLabs ThPU emulator

Run the cell on an x86‑64 Linux Colab CPU runtime. It includes the pinned ThPU source and reuses the 13.82 GB Command‑R Q2_K checkpoint from your earlier cells. On a fresh runtime it downloads the pinned checkpoint and builds the libraries. If your copy is elsewhere, enter its path in **model_path**. Use the same connected runtime to reuse the cache.

**Generate** runs your prompt through the full model. With **decoder_blocks = 1**, the tile executes products and four-term sums for all seven learned attention and feed-forward projections in the first decoder block. The CPU schedules the graph, unpacks and scales weights and activations, combines partial sums, and runs the remaining operations, including attention mixing, RoPE and the vocabulary head. The weights stay in host RAM. The program checks that every expected offloaded projection completes before accepting the next token.

Use a short **raw** prompt for a quick text continuation. Choose **chat** to apply the model’s instruction template. Template tokens count toward runtime. **new_tokens** limits the length of the reply. Output and the operation trace are saved together in the run directory printed by the cell.

**decoder_blocks** accepts 1–40. Each additional block adds 822,083,584 weight × activation products per evaluated token on the emulator. Setting this field to **0** selects just the first block’s value projection, the quickest setting. Reserve **40** for runs where you want every decoder block’s seven projections offloaded and have time for a long emulation.

**Compare one token** runs the optional CPU comparison on the fixed input `Hello`, scores all 256,000 possible next tokens and writes an evidence ZIP. At depth 0 it also zeros the tile's returned projection in a separate run to check how it affects the final prediction. The timing covers one decode per mode. The pinned GGUF triggers llama.cpp warnings about missing pre-tokenizer metadata and its EOS configuration. Both paths use the same tokenizer. This limits what the comparison says about general text quality."""
note["cells"].append(dict(cell_type="markdown", id=uuid4().hex[:10],metadata={},source=intro.splitlines(True)))
code = '''#@title Command-R 35B with the emulated ThPU { display-mode: "form" }
action = "Generate" #@param ["Generate", "Compare one token"]
prompt = "Hello" #@param {type:"string"}
decoder_blocks = 1 #@param {type:"integer"}
new_tokens = 2 #@param {type:"integer"}
input_style = "raw" #@param ["raw", "chat"]
model_path = "" #@param {type:"string"}

import base64, hashlib, io, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
if type(decoder_blocks) is not int or not 0 <= decoder_blocks <= 40:
    raise ValueError("Choose 0 through 40 decoder blocks.")
if type(new_tokens) is not int or not 1 <= new_tokens <= 256:
    raise ValueError("Choose 1 through 256 new tokens.")
if action not in {"Generate", "Compare one token"} or input_style not in {"chat", "raw"}:
    raise ValueError("Choose a listed action and input style.")
if action == "Generate" and not prompt.strip():
    raise ValueError("Enter your prompt.")
payload = base64.b64decode("""PAYLOAD""")
if hashlib.sha256(payload).hexdigest() != "DIGEST":
    raise ValueError("The bundled source was truncated or modified.")
base = Path("/content") if Path("/content").is_dir() else Path.cwd()
src = Path(tempfile.mkdtemp(prefix="thpu_projection_src_", dir=base))
with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
    for name in bundle.namelist():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid path in source bundle.")
    bundle.extractall(src)
env = dict(os.environ, THPU_DECODER_LAYERS=str(decoder_blocks), THPU_NEW_TOKENS=str(new_tokens),
           THPU_INPUT_STYLE=input_style, THPU_PROMPT=prompt, PYTHONUNBUFFERED="1")
if model_path.strip():
    env["MODEL_PATH"] = model_path.strip()
entry = src / ("chat/chat.py" if action == "Generate" else "run/run.py")
print("Source directory:", src, flush=True)
subprocess.run([sys.executable, "-u", str(entry)], env=env, check=True)
'''.replace('PAYLOAD',packed).replace('DIGEST',hashlib.sha256(data).hexdigest())
compile(code, "standalone_cell", "exec")
note["cells"].append(dict(cell_type="code", id=uuid4().hex[:10],metadata={},source=code.splitlines(True),execution_count=None,outputs=[]))
target = dest / 'ThPU_CommandR_Heterogeneous_Inference.ipynb'
target.write_text(json.dumps(note, ensure_ascii=False, indent=1)+"\n")
print(target, target.stat().st_size, len(data))
