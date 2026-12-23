#!/usr/bin/env bash
# Uzun koşularda ara durum: her 10 dakikada verilen dosyaları depoya işler (koşunun takılıp takılmadığı görülebilsin).
while true; do
  sleep 600
  for p in "$@"; do [ -e "$p" ] && git add -f "$p"; done   # var olmayan yol tüm eklemeyi bozmasın
  git diff --cached --quiet && continue
  git -c user.name=bist-lab -c user.email=bist-lab@users.noreply.github.com commit -qm "ilerleme $(date -u +%H:%M)" || continue
  git pull -q --rebase --autostash -X theirs origin "${GITHUB_REF_NAME}" && git push -q origin "HEAD:${GITHUB_REF_NAME}" || git rebase --abort 2>/dev/null
done
