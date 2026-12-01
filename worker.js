/* Book Finder - 특징점 추출 / 페이지 대조 (Web Worker, OpenCV.js)
 *
 * 알고리즘: 특징점(AKAZE 또는 ORB) → Hamming KNN + Lowe ratio test → RANSAC 호모그래피
 *           → 기하학적으로 일관된 매칭(inlier) 수가 가장 많은 페이지 = 정답
 * 사진(일부분)의 특징점을 페이지 특징점에 맞추므로, 사진이 페이지의 일부여도 동작하고
 * 호모그래피로 사진의 네 모서리가 페이지의 어디에 해당하는지도 알 수 있다.
 */
let cv = null, bf = null, CFG = null;
let pages = [];   // [{n, pts: Float32Array, rows, mat: cv.Mat, w, h}]  (이 worker 가 맡은 쪽들만)
let session = null;   // 진행 중인 검색의 사진 특징점
function freeSession() { if (session) { session.Q.forEach((x) => x.mat.delete()); session = null; } }

const ready = (async () => {
  importScripts('vendor/opencv/opencv.js');
  let m = self.cv;
  if (m && typeof m.then === 'function') {
    // OpenCV.js 의 모듈 객체는 then 을 가진 thenable 이라 Promise 로 그대로 resolve 하면 무한 반복한다.
    m = await new Promise((res) => m.then((x) => { delete x.then; setTimeout(() => res(x), 0); }));
  }
  cv = m;
  bf = new cv.BFMatcher(cv.NORM_HAMMING, false);
})();

// ---------------------------------------------------------------- 특징점
function makeDetector() {
  if (CFG.engine === 'orb') {
    const o = new cv.ORB();
    o.setMaxFeatures(CFG.maxFeatures);
    o.setScaleFactor(1.2);
    o.setNLevels(CFG.orbLevels);
    o.setEdgeThreshold(31);
    o.setPatchSize(31);
    o.setFastThreshold(CFG.orbFast);
    return o;
  }
  const a = new cv.AKAZE();
  a.setThreshold(CFG.akazeThreshold);
  return a;
}

/** gray(Uint8Array, w*h) -> {pts: Float32Array(2n), des: Uint8Array(n*cols), rows, cols} (강한 순서로 최대 maxFeatures 개) */
function detect(gray, w, h) {
  const src = new cv.Mat(h, w, cv.CV_8UC1);
  src.data.set(gray);
  const kp = new cv.KeyPointVector();
  const des = new cv.Mat();
  const det = makeDetector();
  const mask = new cv.Mat();
  det.detectAndCompute(src, mask, kp, des);
  const n = kp.size();
  const cols = des.cols;
  const order = new Array(n);
  const resp = new Float32Array(n);
  for (let i = 0; i < n; i++) { order[i] = i; resp[i] = kp.get(i).response; }
  order.sort((a, b) => resp[b] - resp[a]);
  const keep = Math.min(n, CFG.maxFeatures);
  const pts = new Float32Array(keep * 2);
  const out = new Uint8Array(keep * cols);
  for (let k = 0; k < keep; k++) {
    const i = order[k];
    const p = kp.get(i).pt;
    pts[2 * k] = p.x; pts[2 * k + 1] = p.y;
    out.set(des.data.subarray(i * cols, (i + 1) * cols), k * cols);
  }
  src.delete(); kp.delete(); des.delete(); det.delete(); mask.delete();
  return { pts, des: out, rows: keep, cols };
}

/** 회색 이미지를 f 배로 줄인다 (f=1 이면 그대로) */
function resizeGray(gray, w, h, f) {
  if (f === 1) return { gray, w, h };
  const src = new cv.Mat(h, w, cv.CV_8UC1);
  src.data.set(gray);
  const dst = new cv.Mat();
  const nw = Math.max(32, Math.round(w * f)), nh = Math.max(32, Math.round(h * f));
  cv.resize(src, dst, new cv.Size(nw, nh), 0, 0, cv.INTER_AREA);
  const out = new Uint8Array(dst.data);
  src.delete(); dst.delete();
  return { gray: out, w: nw, h: nh };
}

// ---------------------------------------------------------------- 대조
/** query(photo) 설명자와 페이지 설명자를 비교해, ratio test 를 통과한 (photoIdx, pageIdx) 쌍을 돌려준다. */
function ratioMatches(qMat, pageMat) {
  const mv = new cv.DMatchVectorVector();
  bf.knnMatch(qMat, pageMat, mv, 2);
  const a = [], b = [];
  for (let i = 0; i < mv.size(); i++) {
    const v = mv.get(i);
    if (v.size() === 2) {
      const m0 = v.get(0), m1 = v.get(1);
      if (m0.distance < CFG.ratio * m1.distance) { a.push(m0.queryIdx); b.push(m0.trainIdx); }
    }
    v.delete();
  }
  mv.delete();
  return { a, b };
}

function polyArea(q) {
  let s = 0;
  for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; s += q[2 * i] * q[2 * j + 1] - q[2 * j] * q[2 * i + 1]; }
  return s / 2;
}
function isConvex(q) {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4, k = (i + 2) % 4;
    const c = (q[2 * j] - q[2 * i]) * (q[2 * k + 1] - q[2 * j + 1]) - (q[2 * j + 1] - q[2 * i + 1]) * (q[2 * k] - q[2 * j]);
    if (c === 0) return false;
    if (sign === 0) sign = Math.sign(c); else if (Math.sign(c) !== sign) return false;
  }
  return true;
}

/** RANSAC 으로 기하학적으로 일관된 매칭 수를 센다. 정상적인 사각형으로 투영되지 않으면 0 으로 본다. */
function verify(q, qw, qh, page, m) {
  if (m.a.length < CFG.minMatches) return { inliers: 0, quad: null };
  const n = m.a.length;
  const s = new Float32Array(n * 2), d = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    s[2 * i] = q.pts[2 * m.a[i]]; s[2 * i + 1] = q.pts[2 * m.a[i] + 1];
    d[2 * i] = page.pts[2 * m.b[i]]; d[2 * i + 1] = page.pts[2 * m.b[i] + 1];
  }
  const sm = cv.matFromArray(n, 1, cv.CV_32FC2, Array.from(s));
  const dm = cv.matFromArray(n, 1, cv.CV_32FC2, Array.from(d));
  const mask = new cv.Mat();
  const H = cv.findHomography(sm, dm, cv.RANSAC, CFG.ransac, mask);
  let inl = 0, quad = null;
  if (!H.empty() && !mask.empty()) {
    for (let i = 0; i < mask.rows; i++) inl += mask.data[i] ? 1 : 0;
    const c = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, qw, 0, qw, qh, 0, qh]);
    const o = new cv.Mat();
    cv.perspectiveTransform(c, o, H);
    quad = Array.from(o.data32F);
    c.delete(); o.delete();
    const area = Math.abs(polyArea(quad)), pageArea = page.w * page.h;
    if (!isConvex(quad) || area < 0.004 * pageArea || area > 4 * pageArea) { inl = 0; quad = null; }
  }
  sm.delete(); dm.delete(); mask.delete(); H.delete();
  return { inliers: inl, quad };
}

// ---------------------------------------------------------------- 메시지
const handlers = {
  init(p) { CFG = p; return true; },

  extract(p) {
    const r = detect(p.gray, p.w, p.h);
    return { result: r, transfer: [r.pts.buffer, r.des.buffer] };
  },

  clearIndex() {
    for (const p of pages) p.mat.delete();
    pages = [];
    return true;
  },

  addPages(p) {
    for (const x of p.pages) {
      const mat = new cv.Mat(x.rows, x.cols, cv.CV_8UC1);
      mat.data.set(x.des);
      pages.push({ n: x.n, pts: x.pts, rows: x.rows, mat, w: x.w, h: x.h });
    }
    return pages.length;
  },

  /** 검색 1단계: 사진을 여러 크기로 줄여 특징점을 뽑고, 이 worker 가 가진 쪽들을 빠르게 훑어 후보를 추린다. */
  searchPrep(p) {
    freeSession();
    const t0 = performance.now();
    // 책을 얼마나 가까이 찍었는지(글씨가 페이지 이미지보다 몇 배 크게 보이는지)에 따라 잘 맞는 사진 크기가 다르므로
    // 여러 크기로 줄여 각각 특징점을 뽑는다.
    const Q = [];
    for (const f of CFG.queryScales) {
      const im = resizeGray(p.gray, p.w, p.h, f);
      const q = detect(im.gray, im.w, im.h);
      const mat = new cv.Mat(Math.max(q.rows, 1), q.cols || 61, cv.CV_8UC1);
      if (q.rows) mat.data.set(q.des);
      Q.push({ f, w: im.w, h: im.h, q, mat, ok: q.rows >= CFG.minMatches });
    }
    session = { Q };
    const tDetect = Math.round(performance.now() - t0);
    const qCount = Q.reduce((a, x) => a + x.q.rows, 0);
    const live = Q.map((x, k) => k).filter((k) => Q[k].ok);
    if (live.length === 0 || pages.length === 0) return { result: { qCount, tDetect, tPre: 0, cands: [], preAll: null } };

    // 모든 쪽을 후보로 (작은 책) 하거나, 강한 특징점 일부로 빠르게 점수를 매긴다.
    let cands;
    let preAll = null;
    if (p.skipPre) {
      cands = pages.map((pg) => [pg.n, Q.map(() => 1), 0]);
    } else {
      const each = Math.max(20, Math.floor((p.preN || CFG.prefilterN) / live.length));
      const owner = [];
      const chunks = live.map((k) => {
        const n = Math.min(Q[k].q.rows, each);
        for (let r = 0; r < n; r++) owner.push(k);
        return Q[k].q.des.subarray(0, n * Q[k].q.cols);
      });
      const cols = Q[live[0]].q.cols;
      const all = new Uint8Array(owner.length * cols);
      let off = 0;
      for (const c of chunks) { all.set(c, off); off += c.length; }
      const sub = new cv.Mat(owner.length, cols, cv.CV_8UC1);
      sub.data.set(all);
      const scored = pages.map((pg) => {
        const pm = pg.mat.rowRange(0, Math.min(pg.rows, p.preP || CFG.prefilterPage));   // 쪽의 강한 특징점만
        const m = ratioMatches(sub, pm);
        pm.delete();
        const per = Q.map(() => 0);
        for (const a of m.a) per[owner[a]]++;
        return [pg.n, per, m.a.length];
      });
      sub.delete();
      if (CFG.debug) preAll = scored.map((x) => [x[0], x[1]]);
      scored.sort((a, b) => b[2] - a[2]);
      cands = scored.slice(0, p.top);
    }
    return { result: { qCount, tDetect, tPre: Math.round(performance.now() - t0) - tDetect, cands, preAll } };
  },

  /** 검색 2단계: 후보 쪽들을 모든 특징점 + RANSAC 으로 정밀 검증한다. items: [{n, order:[크기 인덱스...]}] */
  searchVerify(p) {
    const Q = session.Q;
    const byN = new Map(pages.map((pg) => [pg.n, pg]));
    const out = [];
    for (const it of p.items) {
      const pg = byN.get(it.n);
      let best = { inliers: -1, quad: null, good: 0, scale: 1 };
      for (const j of it.order) {
        const x = Q[j];
        if (!x.ok) continue;
        const m = ratioMatches(x.mat, pg.mat);
        const v = verify(x.q, x.w, x.h, pg, m);
        if (v.inliers > best.inliers) best = { inliers: v.inliers, quad: v.quad, good: m.a.length, scale: x.f };
      }
      out.push({ n: it.n, good: best.good, inliers: Math.max(0, best.inliers), quad: best.quad, scale: best.scale });
    }
    return out;
  },

  searchEnd() { freeSession(); return true; },
};

onmessage = async (e) => {
  const { id, type, payload } = e.data;
  try {
    await ready;
    const r = handlers[type](payload, (pr) => postMessage({ id, progress: pr }));
    if (r && r.result !== undefined) postMessage({ id, ok: true, result: r.result }, r.transfer || []);
    else postMessage({ id, ok: true, result: r });
  } catch (err) {
    postMessage({ id, ok: false, error: String((err && err.message) || err) });
  }
};
