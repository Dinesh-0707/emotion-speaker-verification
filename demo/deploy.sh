#!/bin/sh
# Build the demo and publish demo/dist to the gh-pages branch (GitHub Pages source).
set -e
cd "$(dirname "$0")"
npm run build
touch dist/.nojekyll
cd dist
rm -rf .git
git init -q -b gh-pages
git add -A
git -c user.name="Dinesh-0707" -c user.email="122439062+Dinesh-0707@users.noreply.github.com" commit -q -m "Deploy demo"
git push -f "${1:-https://github.com/Dinesh-0707/emotion-speaker-verification.git}" gh-pages
rm -rf .git
