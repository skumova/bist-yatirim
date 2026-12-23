#!/usr/bin/env bash
# Uzun koşularda ara durum: her 10 dakikada verilen dosyaları depoya işler (koşunun takılıp takılmadığı görülebilsin).
while true; do
  sleep 600
  git add -f "$@" 2>/dev/null || true
  git diff --cached --quiet && continue
  git -c user.name=bist-lab -c user.email=bist-lab@users.noreply.github.com commit -qm "ilerleme $(date -u +%H:%M)" || continue
  git pull -q --rebase origin "${GITHUB_REF_NAME}" && git push -q origin "HEAD:${GITHUB_REF_NAME}" || git rebase --abort 2>/dev/null
done
