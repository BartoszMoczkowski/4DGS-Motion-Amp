from pathlib import Path

p = Path("scripts/eval_multiview_wobble.py")
lines = p.read_text(encoding="utf-8").splitlines()

for i in range(len(lines)):
    if lines[i].strip() == "for cid, c_data in sorted(payload.cameras.items()):":
        for j in range(i + 1, i + 11):
            if lines[j].startswith("        ") and not lines[j].startswith("            "):
                lines[j] = "    " + lines[j]
        break

p.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Indentation fixed successfully!")
