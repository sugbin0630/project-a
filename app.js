// Book Finder - 메인 스크립트
// PDF 색인(pdf.js 렌더링 → worker 에서 OpenCV.js 특징점 추출 → IndexedDB 저장)과
// 사진 검색(worker 에서 대조) 결과 표시를 담당한다. 서버로 전송되는 데이터는 없다.
import * as pdfjsLib from './vendor/pdfjs/pdf.min.mjs';

pdfjsLib.GlobalWorkerOptions.workerSrc = new URL('./vendor/pdfjs/pdf.worker.min.mjs', import.meta.url).href;
const PDF_OPTS = {
  cMapUrl: new URL('./vendor/pdfjs/cmaps/', import.meta.url).href,
  cMapPacked: true,
  standardFontDataUrl: new URL('./vendor/pdfjs/standard_fonts/', import.meta.url).href,
};

// ------------------------------------------------------------------ 설정 (URL 로 덮어쓸 수 있음: ?engine=orb&minInliers=20)
const CFG = {
  engine: 'akaze',        // 'akaze' | 'orb'
  pageLong: 1200,         // 색인할 페이지 이미지의 긴 변(px)
  queryLong: 1280,        // 사진을 줄일 긴 변(px)
  maxFeatures: 2500,
  jpegQ: 0.72,
  orbLevels: 14, orbFast: 10, akazeThreshold: 0.0008,
  ratio: 0.75,            // Lowe ratio test
  ransac: 4.0,            // RANSAC 재투영 허용 오차(px)
  minMatches: 8,
  minInliers: 15,         // 이 이상이면 '일치'
  minMargin: 2.0,         // 1등 일치도가 2등의 이 배수 이상이어야 '일치' (비슷한 쪽이 여럿이면 하나로 단정하지 않음)
  workers: 4,             // 병렬 worker 수 (기기의 코어 수를 넘지 않음)
  debug: 0,
  deepTop: 30, deepN: 900, deepPage: 2500,   // '더 정밀하게 다시 찾기' 설정
  prefilterN: 300, prefilterPage: 1000, verifyTop: 15, verifyScales: 2,
  queryScales: [1, 0.7, 0.5, 0.35],   // 사진을 이 비율들로 줄여 각각 대조 (촬영 거리에 상관없이 동작하게)
};
for (const [k, v] of new URLSearchParams(location.search)) {
  if (k in CFG) CFG[k] = Array.isArray(CFG[k]) ? v.split(',').map(Number) : typeof CFG[k] === 'number' ? Number(v) : v;
}
window.__bf = { CFG, last: null };

const $ = (id) => document.getElementById(id);
const setState = (s) => { document.body.dataset.state = s; };
const setStatus = (t, cls = '') => { const e = $('status'); e.textContent = t; e.className = 'muted ' + cls; };
const fmtTime = (s) => (s >= 90 ? `${Math.round(s / 60)}분` : `${Math.max(1, Math.round(s))}초`);

// ------------------------------------------------------------------ Worker 풀 (OpenCV.js 를 여러 worker 에서 병렬 실행)
class EngineWorker {
  constructor() {
    this.w = new Worker('worker.js');
    this.rid = 0;
    this.pending = new Map();
    this.w.onmessage = (e) => {
      const m = e.data, p = this.pending.get(m.id);
      if (!p) return;
      this.pending.delete(m.id);
      if (m.ok) p.res(m.result); else p.rej(new Error(m.error));
    };
    this.w.onerror = (e) => setStatus('엔진 오류: ' + (e.message || e), 'bad');
  }
  call(type, payload, transfer = []) {
    return new Promise((res, rej) => {
      const id = ++this.rid;
      this.pending.set(id, { res, rej });
      this.w.postMessage({ id, type, payload }, transfer);
    });
  }
}
const NW = Math.max(1, Math.min(CFG.workers, navigator.hardwareConcurrency || 2));
const pool = Array.from({ length: NW }, () => new EngineWorker());
const workerReady = Promise.all(pool.map((w) => w.call('init', CFG)));
const ownerOf = (n) => (n - 1) % NW;     // n쪽을 맡는 worker

// ------------------------------------------------------------------ IndexedDB (books / feats / thumbs)
let dbp = null;
function db() {
  if (!dbp) {
    dbp = new Promise((res, rej) => {
      const r = indexedDB.open('bookfinder', 1);
      r.onupgradeneeded = () => {
        const d = r.result;
        d.createObjectStore('books', { keyPath: 'id' });
        d.createObjectStore('feats', { keyPath: ['bookId', 'n'] });
        d.createObjectStore('thumbs', { keyPath: ['bookId', 'n'] });
      };
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    });
  }
  return dbp;
}
const reqP = (r) => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
const store = async (name, mode = 'readonly') => (await db()).transaction(name, mode).objectStore(name);
const range = (id) => IDBKeyRange.bound([id, 0], [id, Infinity]);

async function listBooks() { return reqP((await store('books')).getAll()); }
async function putBook(b) { return reqP((await store('books', 'readwrite')).put(b)); }
async function putPage(bookId, n, feat, blob) {
  await reqP((await store('feats', 'readwrite')).put({ bookId, n, ...feat }));
  await reqP((await store('thumbs', 'readwrite')).put({ bookId, n, blob }));
}
async function getFeats(bookId) { return reqP((await store('feats')).getAll(range(bookId))); }
async function getThumb(bookId, n) { const r = await reqP((await store('thumbs')).get([bookId, n])); return r && r.blob; }
async function deleteBook(id) {
  await reqP((await store('feats', 'readwrite')).delete(range(id)));
  await reqP((await store('thumbs', 'readwrite')).delete(range(id)));
  await reqP((await store('books', 'readwrite')).delete(id));
}

// ------------------------------------------------------------------ 상태
let active = null;           // {id, name, pages}
let busy = false;
let cancelIndex = false;

function grayFromCanvas(canvas) {
  const w = canvas.width, h = canvas.height;
  const { data } = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h);
  const g = new Uint8Array(w * h);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = (data[j] * 77 + data[j + 1] * 150 + data[j + 2] * 29) >> 8;
  return g;
}
const toBlob = (canvas, type, q) => new Promise((r) => canvas.toBlob(r, type, q));

// ------------------------------------------------------------------ 책 목록
async function renderBooks() {
  const books = (await listBooks()).filter((b) => b.done).sort((a, b) => b.createdAt - a.createdAt);
  const ul = $('books');
  ul.textContent = '';
  for (const b of books) {
    const li = document.createElement('li');
    if (active && active.id === b.id) li.className = 'active';
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = b.name;
    name.onclick = () => !busy && activateBook(b.id);
    const meta = document.createElement('span');
    meta.className = 'meta';
    meta.textContent = `${b.pages}쪽`;
    const del = document.createElement('button');
    del.className = 'btn small';
    del.textContent = '삭제';
    del.onclick = async () => {
      if (busy || !confirm(`"${b.name}" 색인을 삭제할까요? (PDF 원본은 영향 없음)`)) return;
      if (active && active.id === b.id) { active = null; await Promise.all(pool.map((w) => w.call('clearIndex'))); updateActive(); }
      await deleteBook(b.id);
      renderBooks();
    };
    li.append(name, meta, del);
    ul.append(li);
  }
}

function updateActive() {
  $('active-book').textContent = active ? `선택된 책: ${active.name} (${active.pages}쪽)` : '먼저 책을 선택하거나 PDF를 올려 주세요.';
  for (const id of ['cam-input', 'gal-input']) document.querySelector(`label[for=${id}]`).classList.toggle('disabled', !active);
}

async function activateBook(id) {
  const book = (await listBooks()).find((b) => b.id === id);
  if (!book) return;
  busy = true;
  setState('loading');
  try {
    setStatus('색인을 불러오는 중…');
    await workerReady;
    await Promise.all(pool.map((w) => w.call('clearIndex')));
    const feats = await getFeats(id);
    feats.sort((x, y) => x.n - y.n);
    const mine = pool.map(() => []);
    for (const f of feats) mine[ownerOf(f.n)].push(f);          // 쪽을 worker 들에 나눠 담는다
    await Promise.all(pool.map(async (w, i) => {
      for (let k = 0; k < mine[i].length; k += 25) {
        const chunk = mine[i].slice(k, k + 25);
        await w.call('addPages', { pages: chunk }, chunk.flatMap((c) => [c.pts.buffer, c.des.buffer]));
      }
    }));
    active = { id: book.id, name: book.name, pages: book.pages };
    try { localStorage.setItem('bf-active', id); } catch (_) { /* 저장 불가 환경 */ }
    setStatus('');
    setState('ready');
  } catch (e) {
    setStatus('색인을 불러오지 못했습니다: ' + e.message, 'bad');
    setState('error');
  } finally {
    busy = false;
    updateActive();
    renderBooks();
  }
}

// ------------------------------------------------------------------ PDF 색인
async function indexPdf(file) {
  if (busy) return;
  busy = true;
  cancelIndex = false;
  setState('indexing');
  $('index-box').hidden = false;
  $('pdf-input').disabled = true;
  const id = Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
  let created = false, doc = null;
  try {
    await workerReady;
    $('index-text').textContent = 'PDF를 여는 중…';
    doc = await pdfjsLib.getDocument({ data: await file.arrayBuffer(), ...PDF_OPTS }).promise;
    const total = doc.numPages;
    const book = { id, name: file.name.replace(/\.pdf$/i, ''), pages: total, done: false, createdAt: Date.now() };
    await putBook(book);
    created = true;

    const canvas = document.createElement('canvas');
    const t0 = performance.now();
    let done = 0;
    // 렌더링(메인 스레드)과 특징점 추출(worker 들)을 겹쳐서 진행: NW쪽씩 묶어 worker 들에 동시에 맡긴다.
    const flush = async (batch) => {
      for (const b of batch) {
        const f = await b.p;
        await putPage(id, b.n, { pts: f.pts, des: f.des, rows: f.rows, cols: f.cols, w: b.w, h: b.h }, b.blob);
        done++;
      }
      const el = (performance.now() - t0) / 1000;
      $('bar').value = (done / total) * 100;
      $('index-text').textContent = `${done} / ${total}쪽 분석 중 · 남은 시간 약 ${fmtTime((el / done) * (total - done))}`;
    };
    let batch = [], inflight = null;
    for (let n = 1; n <= total; n++) {
      if (cancelIndex) throw new Error('cancelled');
      const page = await doc.getPage(n);
      const v0 = page.getViewport({ scale: 1 });
      const vp = page.getViewport({ scale: CFG.pageLong / Math.max(v0.width, v0.height) });
      canvas.width = Math.round(vp.width);
      canvas.height = Math.round(vp.height);
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      ctx.fillStyle = '#fff';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      await page.render({ canvasContext: ctx, viewport: vp }).promise;
      page.cleanup();

      const gray = grayFromCanvas(canvas);
      const blob = await toBlob(canvas, 'image/jpeg', CFG.jpegQ);
      batch.push({ n, w: canvas.width, h: canvas.height, blob, p: pool[ownerOf(n)].call('extract', { gray, w: canvas.width, h: canvas.height }, [gray.buffer]) });
      if (batch.length === NW || n === total) {
        const prev = inflight;
        inflight = flush(batch);
        batch = [];
        if (prev) await prev;
      }
    }
    if (inflight) await inflight;
    book.done = true;
    await putBook(book);
    $('index-text').textContent = `완료: ${total}쪽 (${fmtTime((performance.now() - t0) / 1000)} 소요)`;
    await renderBooks();
    busy = false;
    await activateBook(id);
  } catch (e) {
    if (created) await deleteBook(id).catch(() => {});
    $('index-text').textContent = e.message === 'cancelled' ? '중지했습니다.' : 'PDF를 처리하지 못했습니다: ' + e.message;
    setState('error');
  } finally {
    if (doc) doc.destroy();
    busy = false;
    $('pdf-input').disabled = false;
    $('pdf-input').value = '';
    setTimeout(() => { if (!busy) $('index-box').hidden = true; }, 4000);
    renderBooks();
  }
}

// ------------------------------------------------------------------ 사진 검색
/** worker 들에 나눠 맡긴 검색을 합친다: ① 각자 맡은 쪽에서 후보 선별 → ② 전체 상위 후보를 주인 worker 가 정밀 검증 */
async function searchAll(gray, w, h, onProgress, deep = false) {
  const t0 = performance.now();
  // 정밀 검증할 후보 수: 책이 클수록 정답이 1단계에서 아래로 밀릴 수 있어 늘린다 (40쪽→5개, 300쪽→15개)
  const topK = deep ? CFG.deepTop : Math.min(CFG.verifyTop, Math.max(5, Math.ceil(active.pages / 20)));
  const skipPre = active.pages <= topK;                      // 아주 작은 책은 선별 없이 전부 검증
  onProgress(15, '사진 분석 · 후보 페이지 선별 중…');
  const preps = await Promise.all(pool.map((wk) => {
    const g = gray.slice();
    return wk.call('searchPrep', { gray: g, w, h, skipPre, top: topK, preN: deep ? CFG.deepN : 0, preP: deep ? CFG.deepPage : 0 }, [g.buffer]);
  }));
  const tPrep = performance.now() - t0;

  let cands = [];
  preps.forEach((r, i) => r.cands.forEach((c) => cands.push({ n: c[0], per: c[1], good: c[2], wk: i })));
  if (!skipPre) { cands.sort((x, y) => y.good - x.good); cands = cands.slice(0, topK); }

  onProgress(60, `후보 ${cands.length}쪽 정밀 검증 중…`);
  const items = pool.map(() => []);
  cands.forEach((c, rank) => {
    const order = c.per.map((_, j) => j).sort((p, q) => c.per[q] - c.per[p]);
    items[c.wk].push({ n: c.n, order: skipPre ? order : order.slice(0, rank < 3 ? CFG.verifyScales : 1) });
  });
  const verified = (await Promise.all(pool.map((wk, i) => (items[i].length ? wk.call('searchVerify', { items: items[i] }) : []))))
    .flat();
  await Promise.all(pool.map((wk) => wk.call('searchEnd')));

  verified.sort((x, y) => y.inliers - x.inliers || y.good - x.good);
  const ms = Math.round(performance.now() - t0);
  return {
    results: verified.slice(0, 6), qCount: preps[0].qCount, ms,
    pre: cands.slice(0, 15).map((c) => [c.n, c.good]),
    preAll: CFG.debug ? preps.flatMap((r) => r.preAll || []) : null,
    timing: { prep: Math.round(tPrep), verify: ms - Math.round(tPrep), workers: NW },
  };
}

async function loadPhotoCanvas(file) {
  let bmp;
  try { bmp = await createImageBitmap(file, { imageOrientation: 'from-image' }); }
  catch (_) {
    bmp = await new Promise((res, rej) => {
      const im = new Image();
      im.onload = () => res(im);
      im.onerror = () => rej(new Error('사진을 읽을 수 없습니다'));
      im.src = URL.createObjectURL(file);
    });
  }
  const sw = bmp.width, sh = bmp.height;
  const s = Math.min(1, CFG.queryLong / Math.max(sw, sh));
  const c = document.createElement('canvas');
  c.width = Math.round(sw * s);
  c.height = Math.round(sh * s);
  c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
  if (bmp.close) bmp.close();
  return c;
}

let lastPhoto = null;
async function searchPhoto(file) {
  if (busy || !active) return;
  busy = true;                       // loadPhotoCanvas 동안에도 중복 실행 방지
  try { lastPhoto = await loadPhotoCanvas(file); }
  catch (e) { busy = false; setStatus('검색에 실패했습니다: ' + e.message, 'bad'); setState('error'); return; }
  busy = false;
  await runQuery(lastPhoto, false);
  for (const id of ['cam-input', 'gal-input']) $(id).value = '';
}

async function runQuery(photo, deep) {
  if (busy || !active) return;
  busy = true;
  setState('searching');
  $('result').hidden = true;
  const bar = $('search-bar');
  try {
    setStatus(deep ? '더 정밀하게 분석하는 중… (시간이 더 걸립니다)' : '사진을 분석하는 중…');
    const gray = grayFromCanvas(photo);
    bar.hidden = false;
    bar.value = 0;
    const res = await searchAll(gray, photo.width, photo.height, (v, msg) => { bar.value = v; setStatus(msg); }, deep);
    res.deep = deep;
    window.__bf.last = res;
    setStatus(`검색 완료 (${(res.ms / 1000).toFixed(1)}초, 특징점 ${res.qCount}개)`);
    await showResult(res, photo);
    setState('done');
  } catch (e) {
    setStatus('검색에 실패했습니다: ' + e.message, 'bad');
    setState('error');
  } finally {
    bar.hidden = true;
    busy = false;
  }
}

// ------------------------------------------------------------------ 결과 표시
let view = { n: 1, quads: new Map() };
let altUrls = [];

async function drawPage(n) {
  view.n = n;
  const blob = await getThumb(active.id, n);
  if (!blob) return;
  const bmp = await createImageBitmap(blob);
  const c = $('res-canvas');
  c.width = bmp.width;
  c.height = bmp.height;
  const ctx = c.getContext('2d');
  ctx.drawImage(bmp, 0, 0);
  const q = view.quads.get(n);
  if (q) {
    const lw = Math.max(4, c.width / 150);
    ctx.beginPath();
    ctx.moveTo(q[0], q[1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(q[2 * i], q[2 * i + 1]);
    ctx.closePath();
    ctx.fillStyle = 'rgba(0, 200, 90, 0.16)';
    ctx.fill();
    ctx.lineWidth = lw;
    ctx.strokeStyle = 'rgb(0, 200, 90)';
    ctx.stroke();
  }
  bmp.close();
  $('prev').disabled = n <= 1;
  $('next').disabled = n >= active.pages;
  $('res-title').textContent = view.title.replace('{n}', n);
}

async function showResult(res, photo) {
  const r = res.results;
  const best = r[0];
  const second = r[1] ? r[1].inliers : 0;
  const strong = !!best && best.inliers >= CFG.minInliers;
  const ambiguous = strong && best.inliers < CFG.minMargin * second;   // 2등과 비슷하면 하나로 단정하지 않는다
  const found = strong && !ambiguous;
  $('deep').hidden = !!found || res.deep;      // 못 찾았고 아직 정밀 검색을 안 했다면 버튼 표시
  view.quads = new Map(r.filter((x) => x.quad && x.inliers >= CFG.minInliers).map((x) => [x.n, x.quad]));
  $('result').hidden = false;

  const pc = $('photo-canvas');
  pc.width = photo.width;
  pc.height = photo.height;
  pc.getContext('2d').drawImage(photo, 0, 0);

  if (!best) {
    view.title = '일치하는 페이지를 찾지 못했습니다';
    $('res-title').textContent = view.title;
    $('res-sub').textContent = '사진에서 특징을 충분히 찾지 못했습니다. 글자나 그림이 더 많이 보이도록 다시 찍어 보세요.';
    $('res-canvas').width = 1; $('res-canvas').height = 1;
    $('alt-box').hidden = true;
    return;
  }
  if (found) {
    const label = best.inliers >= CFG.minInliers * 3 ? '매우 확실' : '일치';
    view.title = `{n}쪽`;
    $('res-sub').innerHTML = '';
    const sp = document.createElement('span');
    sp.className = best.inliers >= CFG.minInliers * 3 ? 'ok' : 'warn';
    sp.textContent = `${label} · 일치도 ${best.inliers} (기준 ${CFG.minInliers})`;
    $('res-sub').append(`총 ${active.pages}쪽 중 · `, sp, ' · 초록 상자가 사진이 찍힌 위치입니다');
    await drawPage(best.n);
  } else if (ambiguous) {
    const list = r.filter((x) => x.inliers >= CFG.minInliers).map((x) => `${x.n}쪽(${x.inliers})`).join(', ');
    view.title = '비슷한 페이지가 여러 개라 하나로 정하지 못했습니다 ({n}쪽 표시 중)';
    $('res-sub').textContent = `후보: ${list}. 아래 "다른 후보"를 눌러 확인하거나, 그림·제목이 함께 보이게 다시 찍어 보세요.`;
    await drawPage(best.n);
  } else {
    view.title = '확실히 일치하는 페이지를 찾지 못했습니다 ({n}쪽 표시 중)';
    $('res-sub').textContent = `가장 가까운 후보: ${best.n}쪽 (일치도 ${best.inliers}, 기준 ${CFG.minInliers}). 더 넓게, 초점을 맞춰 다시 찍어 보세요.`;
    await drawPage(best.n);
  }

  // 다른 후보 썸네일
  for (const u of altUrls) URL.revokeObjectURL(u);
  altUrls = [];
  const box = $('alts');
  box.textContent = '';
  const alts = r.filter((x) => x.n !== best.n).slice(0, 4);
  $('alt-box').hidden = alts.length === 0;
  for (const a of alts) {
    const blob = await getThumb(active.id, a.n);
    if (!blob) continue;
    const url = URL.createObjectURL(blob);
    altUrls.push(url);
    const d = document.createElement('div');
    d.className = 'alt';
    d.innerHTML = `<img alt=""><div></div>`;
    d.querySelector('img').src = url;
    d.querySelector('div').textContent = `${a.n}쪽 · ${a.inliers}`;
    d.onclick = () => { view.title = '{n}쪽 (다른 후보)'; drawPage(a.n); $('res-canvas').scrollIntoView({ behavior: 'smooth', block: 'start' }); };
    box.append(d);
  }
}

// ------------------------------------------------------------------ 이벤트
$('pdf-input').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) indexPdf(f); });
$('cancel-index').addEventListener('click', () => { cancelIndex = true; });
$('deep').addEventListener('click', () => { if (lastPhoto) runQuery(lastPhoto, true); });
for (const id of ['cam-input', 'gal-input']) {
  $(id).addEventListener('change', (e) => { const f = e.target.files[0]; if (f) searchPhoto(f); });
}
$('prev').addEventListener('click', () => { view.title = '{n}쪽'; if (view.n > 1) drawPage(view.n - 1); });
$('next').addEventListener('click', () => { view.title = '{n}쪽'; if (view.n < active.pages) drawPage(view.n + 1); });

// ------------------------------------------------------------------ 시작
(async () => {
  updateActive();
  setState('loading-engine');
  setStatus('엔진을 준비하는 중…');
  try {
    await workerReady;
    // 색인 도중에 닫혀서 미완성인 책은 정리
    for (const b of await listBooks()) if (!b.done) await deleteBook(b.id);
    await renderBooks();
    let last = null;
    try { last = localStorage.getItem('bf-active'); } catch (_) { /* ignore */ }
    const books = await listBooks();
    const pick = books.find((b) => b.id === last) || (books.length === 1 ? books[0] : null);
    if (pick) await activateBook(pick.id); else { setStatus(''); setState('idle'); }
  } catch (e) {
    setStatus('엔진을 시작하지 못했습니다: ' + e.message, 'bad');
    setState('error');
  }
})();
