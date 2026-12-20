# -*- coding: utf-8 -*-
"""Substitui o marcador <PROJECT_ROOT> (inserido na anonimização de caminhos locais) pela raiz
deste pacote, nos scripts .py/.ps1/.sh. Uso:  python tools/ajustar_caminhos.py  (executar na raiz do pacote).
Não faz parte do pipeline original; foi gerado para a publicação."""
import os, sys
root = os.path.abspath(os.getcwd())
n = 0
for r, ds, fs in os.walk(root):
    ds[:] = [d for d in ds if d not in (".git", ".venv", "__pycache__")]
    for f in fs:
        if f.endswith((".py", ".ps1", ".sh")) and f != "ajustar_caminhos.py":
            p = os.path.join(r, f)
            s = open(p, encoding="utf-8", errors="surrogateescape").read()
            if "<PROJECT_ROOT>" in s:
                open(p, "w", encoding="utf-8", errors="surrogateescape").write(s.replace("<PROJECT_ROOT>", root)); n += 1
print(n, "arquivos ajustados para", root)
