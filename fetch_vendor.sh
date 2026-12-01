#!/bin/sh
# vendor/ 폴더(pdf.js, OpenCV.js)를 npm에서 내려받아 채웁니다. 저장소에 vendor/ 를 올리지 않아도 되게 하는 용도.
set -e
D=$(mktemp -d); cd "$D"
npm init -y >/dev/null
npm install pdfjs-dist@4.10.38 @techstark/opencv-js@4.10.0-release.1 >/dev/null
cd - >/dev/null
mkdir -p vendor/pdfjs vendor/opencv
cp "$D/node_modules/pdfjs-dist/build/pdf.min.mjs" "$D/node_modules/pdfjs-dist/build/pdf.worker.min.mjs" vendor/pdfjs/
cp -r "$D/node_modules/pdfjs-dist/cmaps" "$D/node_modules/pdfjs-dist/standard_fonts" vendor/pdfjs/
cp "$D/node_modules/pdfjs-dist/LICENSE" vendor/pdfjs/
cp "$D/node_modules/@techstark/opencv-js/dist/opencv.js" vendor/opencv/
cp "$D/node_modules/@techstark/opencv-js/LICENSE" vendor/opencv/ 2>/dev/null || true
echo "vendor/ 준비 완료"
