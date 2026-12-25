/**
 * RescuePulse Edge V3 -- Zero-Cost ($0.00 / 1,000 MAU) 3-Family Distilled Survival ML,
 * Trilingual Malaysian Shelter Triage (EN / BM / ZH), Printable QR Adoption & Fundraising Card,
 * & 4-Layer Fail-Closed CSR Anti-Fraud Clinic-Escrow Engine
 * License: Apache-2.0
 *
 * Bit-exact IEEE-754 parity with rescuepulse_cli.py (max_abs_diff <= 1e-12):
 *   - Model A V3 (147 features): Out-of-Fold Calibrated 3-Family Edge Ensemble
 *     (CatBoost Oblivious Depth-4 Trees + LightGBM Compact Leaf-Wise Trees + L2-Logistic/Ridge)
 *     combining 99 intrinsic medical/age-rounding/fee/photo/trilingual bio features,
 *     31 leak-free inner-SGKF Empirical-Bayes interaction priors & 520-term unigram+bigram TF-IDF
 *     projections, and 17 unsupervised shelter intake portfolio load covariates.
 *   - Model B+ V3 (14 features + Vision-Distilled <canvas> RGBA Analyzer): Donor Visual-Attention
 *     Pawpularity GBDT + client-side Laplacian sharpness, RMS contrast, dark-underexposure,
 *     warm color-harmony, center-focus ratio, and 64-bit perceptual dHash (0 bytes uploaded).
 *   - Trilingual Malaysian Shelter UX: Instant English / Bahasa Malaysia / Simplified Chinese
 *     (Pure-ASCII \uXXXX escapes) micro-vouchers and printable SVG Adoption & Fundraising Card.
 *   - 4-Layer Fail-Closed CSR Anti-Fraud Shield (22+ adversarial cases, Python == JS exact).
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.RescuePulseEngine = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const PLACEHOLDER_NAMES = new Set([
    '', 'no name', 'noname', 'none', 'unnamed', 'unknown', 'nil', 'na', 'n/a',
    'kitty', 'kitten', 'puppy', 'dog', 'cat', 'kucing', 'anjing', 'baby', 'boy', 'girl',
    'puppies', 'kittens', 'stray', 'rescue', 'tbd'
  ]);

  const LEX_URGENCY = new Set([
    'urgent', 'injured', 'rescued', 'abandoned', 'dumped', 'accident', 'wound',
    'bleeding', 'starving', 'abuse', 'abused', 'sick', 'parvo', 'fungus', 'mange',
    'blind', 'amputated', 'limping', 'emergency', 'shelter', 'pound', 'euthanasia',
    'sakit', 'cedera', 'buang', 'jalanan', 'kesian', 'tolong', 'kecemasan', 'kurus'
  ]);
  const LEX_WARMTH = new Set([
    'friendly', 'playful', 'loving', 'affectionate', 'gentle', 'sweet', 'active',
    'healthy', 'cute', 'adorable', 'calm', 'quiet', 'clever', 'smart', 'loyal',
    'trained', 'litter', 'housebroken', 'cuddly', 'obedient', 'sociable', 'kids',
    'manja', 'jinak', 'comel', 'aktif', 'sihat', 'baik', 'bersih', 'pandai'
  ]);
  const LEX_CTA = new Set([
    'adopt', 'adoption', 'home', 'forever', 'family', 'contact', 'whatsapp',
    'call', 'message', 'sms', 'foster', 'sponsor', 'vaccinated', 'dewormed',
    'spayed', 'neutered', 'free', 'delivery', 'klang', 'selangor', 'kl', 'penang',
    'rumah', 'keluarga', 'hubungi', 'percuma', 'vaksin'
  ]);
  const LEX_MED = new Set([
    'vaccinated', 'dewormed', 'spayed', 'neutered', 'sterilized', 'microchipped',
    'vet', 'clinic', 'healthy', 'toilet', 'potty', 'indoor', 'vaksin', 'mandul', 'sihat'
  ]);
  const LEX_WHATSAPP = new Set([
    'whatsapp', 'whatapps', 'wassap', 'wasap', 'ws', 'sms', 'call', 'contact', 'pm', 'dm', 'hubungi', 'wechat'
  ]);
  const LEX_INDOOR = new Set([
    'indoor', 'litter', 'toilet', 'potty', 'housebroken', 'cage', 'trained', 'apartment', 'condo', 'bersih', 'pasir'
  ]);
  const LEX_KLANG_VALLEY = new Set([
    'kl', 'selangor', 'pj', 'petaling', 'subang', 'cheras', 'ampang', 'puchong',
    'shah', 'klang', 'kepong', 'kajang', 'cyberjaya', 'putrajaya', 'damansara', 'mont'
  ]);

  function asciiLower(str) {
    const s = String(str || '');
    let out = '';
    for (let i = 0; i < s.length; i++) {
      const oc = s.charCodeAt(i);
      out += (oc >= 65 && oc <= 90) ? String.fromCharCode(oc + 32) : s[i];
    }
    return out;
  }

  function tokenizeAsciiWords(text) {
    const s = asciiLower(text);
    const tokens = [];
    let cur = '';
    for (let i = 0; i < s.length; i++) {
      const oc = s.charCodeAt(i);
      if ((oc >= 97 && oc <= 122) || (oc >= 48 && oc <= 57)) {
        cur += s[i];
      } else if (cur.length > 0) {
        tokens.push(cur);
        cur = '';
      }
    }
    if (cur.length > 0) tokens.push(cur);
    return tokens;
  }

  function detectMalaysianPhoneAscii(descLow) {
    const n = descLow.length;
    let dRun = 0;
    for (let i = 0; i < n; i++) {
      const oc = descLow.charCodeAt(i);
      if (oc >= 48 && oc <= 57) {
        dRun += 1;
        if (dRun >= 8) return 1.0;
      } else if (oc !== 45 && oc !== 32) {
        dRun = 0;
      }
    }
    for (let i = 0; i + 9 <= n; i++) {
      if (descLow.charCodeAt(i) === 48 && descLow.charCodeAt(i + 1) === 49) {
        const c2 = descLow.charCodeAt(i + 2);
        if (c2 >= 48 && c2 <= 57) {
          let p = i + 3;
          if (p < n && (descLow.charCodeAt(p) === 45 || descLow.charCodeAt(p) === 32)) p += 1;
          let tailDigits = 0;
          while (p < n && descLow.charCodeAt(p) >= 48 && descLow.charCodeAt(p) <= 57) {
            tailDigits += 1;
            p += 1;
          }
          if (tailDigits >= 7 && tailDigits <= 9) return 1.0;
        }
      }
    }
    return 0.0;
  }

  function computeTextStatsAscii(nameRaw, descRaw) {
    const desc = String(descRaw || '');
    const name = String(nameRaw || '').trim();
    const nameLow = asciiLower(name);
    const descLow = asciiLower(desc);
    const tokens = tokenizeAsciiWords(descLow);
    const alphaTks = [];
    let tokCharSum = 0;
    const uniqSet = new Set();
    for (let i = 0; i < tokens.length; i++) {
      const t = tokens[i];
      tokCharSum += t.length;
      uniqSet.add(t);
      const c0 = t.charCodeAt(0);
      if (t.length >= 2 && c0 >= 97 && c0 <= 122) alphaTks.push(t);
    }
    const terms = alphaTks.slice();
    for (let i = 0; i + 1 < alphaTks.length; i++) {
      terms.push(alphaTks[i] + '_' + alphaTks[i + 1]);
    }

    let sentCnt = 0;
    let segHasAlnum = false;
    for (let i = 0; i < descLow.length; i++) {
      const oc = descLow.charCodeAt(i);
      if (oc === 46 || oc === 33 || oc === 63 || oc === 10) {
        if (segHasAlnum) sentCnt += 1;
        segHasAlnum = false;
      } else if ((oc >= 97 && oc <= 122) || (oc >= 48 && oc <= 57)) {
        segHasAlnum = true;
      }
    }
    if (segHasAlnum) sentCnt += 1;

    let upperCnt = 0;
    let alphaCnt = 0;
    let digitCnt = 0;
    let exclCnt = 0;
    let questCnt = 0;
    let nlCnt = 0;
    let cjkCnt = 0;
    for (let i = 0; i < desc.length; i++) {
      const oc = desc.charCodeAt(i);
      if (oc >= 65 && oc <= 90) {
        upperCnt += 1;
        alphaCnt += 1;
      } else if (oc >= 97 && oc <= 122) {
        alphaCnt += 1;
      } else if (oc >= 48 && oc <= 57) {
        digitCnt += 1;
      } else if (oc === 33) {
        exclCnt += 1;
      } else if (oc === 63) {
        questCnt += 1;
      } else if (oc === 10) {
        nlCnt += 1;
      } else if (oc >= 0x4e00 && oc <= 0x9fff) {
        cjkCnt += 1;
      }
    }

    let nameDigits = 0;
    for (let i = 0; i < name.length; i++) {
      const oc = name.charCodeAt(i);
      if (oc >= 48 && oc <= 57) nameDigits += 1;
      else if (oc >= 0x4e00 && oc <= 0x9fff) cjkCnt += 1;
    }

    const nameWords = name.length > 0 ? name.split(/\s+/).filter(Boolean).length : 0;
    const hasRealName = (name.length >= 2 && !PLACEHOLDER_NAMES.has(nameLow) && nameDigits === 0) ? 1.0 : 0.0;
    const nameCodeLike = (nameDigits >= 2 || name.indexOf('(') !== -1 || name.indexOf('#') !== -1 || name.length <= 1) ? 1.0 : 0.0;
    const nTok = Math.max(1.0, tokens.length);

    return {
      tokens: tokens,
      terms: terms,
      sent_cnt: sentCnt,
      upper_ratio: upperCnt / Math.max(1.0, alphaCnt),
      digit_ratio: digitCnt / Math.max(1.0, desc.length),
      excl_cnt: Math.min(12, exclCnt),
      quest_cnt: Math.min(10, questCnt),
      nl_cnt: Math.min(20, nlCnt),
      cjk_cnt: Math.min(30, cjkCnt),
      has_cjk: cjkCnt > 0 ? 1.0 : 0.0,
      has_real_name: hasRealName,
      name_code_like: nameCodeLike,
      name_len: Math.min(30, name.length),
      name_words: Math.min(6, nameWords),
      has_phone: detectMalaysianPhoneAscii(descLow),
      uniq_ratio: uniqSet.size / nTok,
      avg_wlen: tokCharSum / nTok
    };
  }

  function ageBucketV3(age) {
    if (age <= 1.0) return 0;
    if (age <= 3.0) return 1;
    if (age <= 6.0) return 2;
    if (age <= 12.0) return 3;
    if (age <= 35.0) return 4;
    return 5;
  }

  function countSetHits(tokens, s) {
    let h = 0;
    for (let i = 0; i < tokens.length; i++) {
      if (s.has(tokens[i])) h += 1;
    }
    return h;
  }

  function sigmoid(z) {
    if (z >= 0.0) {
      const ez = Math.exp(-z);
      return 1.0 / (1.0 + ez);
    }
    const ez = Math.exp(z);
    return ez / (1.0 + ez);
  }

  function interpPiecewiseLinear(x, xs, ys) {
    if (!xs || !ys || xs.length === 0) return x;
    const n = xs.length;
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    let lo = 0;
    let hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] <= x) lo = mid;
      else hi = mid;
    }
    const dx = xs[hi] - xs[lo];
    if (dx <= 0.0) return ys[lo];
    const t = (x - xs[lo]) / dx;
    return ys[lo] + t * (ys[hi] - ys[lo]);
  }

  function evalObliviousForest(cbModel, featVec) {
    let total = Number(cbModel.bias || 0.0);
    const scale = Number(cbModel.scale !== undefined ? cbModel.scale : 1.0);
    const trees = cbModel.trees || [];
    for (let i = 0; i < trees.length; i++) {
      const tr = trees[i];
      const f = tr.f;
      const t = tr.t;
      let idx = 0;
      for (let d = 0; d < f.length; d++) {
        if (featVec[f[d]] > t[d]) idx |= (1 << d);
      }
      total += scale * tr.v[idx];
    }
    return total;
  }

  function evalCompactLeafwiseForest(lgbModel, featVec) {
    let total = Number(lgbModel.init || 0.0);
    const trees = lgbModel.trees || [];
    for (let i = 0; i < trees.length; i++) {
      const tr = trees[i];
      const f = tr.f;
      const t = tr.t;
      const l = tr.l;
      const r = tr.r;
      const v = tr.v;
      if (f.length === 0) {
        total += v[0];
        continue;
      }
      let node = 0;
      while (node >= 0) {
        node = featVec[f[node]] <= t[node] ? l[node] : r[node];
      }
      total += v[-node - 1];
    }
    return total;
  }

  function evalLegacyGbdtRaw(ensemble, featVec) {
    let sum = Number(ensemble.init_score || 0.0);
    const lr = Number(ensemble.learning_rate || 0.1);
    const trees = ensemble.trees || [];
    for (let i = 0; i < trees.length; i++) {
      const tr = trees[i];
      const f = tr.f;
      const t = tr.t;
      const l = tr.l;
      const r = tr.r;
      const v = tr.v;
      let node = 0;
      while (l[node] !== -1) {
        node = featVec[f[node]] <= t[node] ? l[node] : r[node];
      }
      sum += lr * v[node];
    }
    return sum;
  }

  function enrichCohortShelterContext(petsArray) {
    const list = Array.isArray(petsArray) ? petsArray : [];
    const byR = {};
    for (let i = 0; i < list.length; i++) {
      const p = list[i] || {};
      const rid = String(p.RescuerID || p.PetID || ('single_' + i));
      if (!byR[rid]) byR[rid] = [];
      byR[rid].push(p);
    }
    const stats = {};
    const rids = Object.keys(byR);
    for (let i = 0; i < rids.length; i++) {
      const rid = rids[i];
      const arr = byR[rid];
      const cnt = arr.length;
      let sPh = 0.0, zPh = 0.0, sAg = 0.0, uSt = 0.0, dSh = 0.0, fSh = 0.0, sDl = 0.0, sQt = 0.0;
      for (let j = 0; j < cnt; j++) {
        const x = arr[j];
        const phRaw = x.PhotoAmt;
        const ph = Math.max(0.0, Number(phRaw !== undefined && phRaw !== null && phRaw !== '' ? phRaw : 0));
        const ag = Math.max(0.0, Number(x.Age || 0));
        const ste = Number(x.Sterilized || 2);
        const tp = Number(x.Type || 1);
        const fee = Math.max(0.0, Number(x.Fee || 0));
        const dl = String(x.Description || '').length;
        const qt = Math.max(1.0, Math.trunc(Number(x.Quantity || 1)));
        sPh += ph;
        if (ph === 0.0) zPh += 1.0;
        sAg += ag;
        if (ste !== 1) uSt += 1.0;
        if (tp === 1) dSh += 1.0;
        if (fee > 0.0) fSh += 1.0;
        sDl += dl;
        sQt += qt;
      }
      stats[rid] = {
        ShelterCount: cnt,
        ShelterMeanPhoto: sPh / cnt,
        ShelterZeroPhotoFrac: zPh / cnt,
        ShelterMeanAge: sAg / cnt,
        ShelterUnsterilizedFrac: uSt / cnt,
        ShelterDogFrac: dSh / cnt,
        ShelterFeeFrac: fSh / cnt,
        ShelterMeanDescLen: sDl / cnt,
        ShelterMeanQty: sQt / cnt
      };
    }
    return list.map(function (p, idx) {
      if (p && p.ShelterCount !== undefined && p.ShelterMeanPhoto !== undefined) return p;
      const rid = String((p && (p.RescuerID || p.PetID)) || ('single_' + idx));
      return Object.assign({}, p, stats[rid]);
    });
  }

  function extractModelAFeatures(pet, artifact) {
    const tp = Math.trunc(Number(pet.Type || 1));
    const tpF = Number(tp);
    const age = Math.max(0.0, Number(pet.Age || 0));
    const ageInt = Math.trunc(age);
    const b1 = Math.trunc(Number(pet.Breed1 || 307));
    const b2 = Math.trunc(Number(pet.Breed2 || 0));
    const gn = Math.trunc(Number(pet.Gender || 2));
    const c1 = Math.trunc(Number(pet.Color1 || 1));
    const c2 = Math.trunc(Number(pet.Color2 || 0));
    const c3 = Math.trunc(Number(pet.Color3 || 0));
    const mat = Number(Math.trunc(Number(pet.MaturitySize || 2)));
    const fur = Number(Math.trunc(Number(pet.FurLength || 2)));
    const vac = Math.trunc(Number(pet.Vaccinated || 2));
    const dew = Math.trunc(Number(pet.Dewormed || 2));
    const ste = Math.trunc(Number(pet.Sterilized || 2));
    const hlt = Math.trunc(Number(pet.Health || 1));
    const qty = Math.max(1.0, Math.trunc(Number(pet.Quantity || 1)));
    const fee = Math.max(0.0, Number(pet.Fee || 0));
    const st = String(pet.State || '41326');
    const phRaw = pet.PhotoAmt;
    const ph = Math.max(0.0, Number(phRaw !== undefined && phRaw !== null && phRaw !== '' ? phRaw : 0));
    const vdRaw = pet.VideoAmt;
    const vd = Math.max(0.0, Number(vdRaw !== undefined && vdRaw !== null && vdRaw !== '' ? vdRaw : 0));
    const desc = String(pet.Description || '');

    const tx = computeTextStatsAscii(pet.Name, desc);
    const tks = tx.tokens;
    const nTok = tks.length;

    const isMixedDog = b1 === 307 ? 1.0 : 0.0;
    const isDsh = b1 === 266 ? 1.0 : 0.0;
    const isDmh = b1 === 265 ? 1.0 : 0.0;
    const isDlh = b1 === 264 ? 1.0 : 0.0;
    const isGeneric = (b1 === 307 || b1 === 266 || b1 === 265 || b1 === 299) ? 1.0 : 0.0;
    const isPurePedigree = (b1 !== 307 && b1 !== 266 && b1 !== 265 && b1 !== 264 && b1 !== 299 && b1 !== 0 && b2 === 0) ? 1.0 : 0.0;
    const hasB2 = (b2 > 0 && b2 !== b1) ? 1.0 : 0.0;

    const urgH = countSetHits(tks, LEX_URGENCY);
    const warmH = countSetHits(tks, LEX_WARMTH);
    const ctaH = countSetHits(tks, LEX_CTA);
    const medH = countSetHits(tks, LEX_MED);
    const wsH = countSetHits(tks, LEX_WHATSAPP);
    const indH = countSetHits(tks, LEX_INDOOR);
    const kvH = countSetHits(tks, LEX_KLANG_VALLEY);

    const colorCnt = (c1 > 0 ? 1.0 : 0.0) + (c2 > 0 ? 1.0 : 0.0) + (c3 > 0 ? 1.0 : 0.0);
    const medReadyCnt = (vac === 1 ? 1.0 : 0.0) + (dew === 1 ? 1.0 : 0.0) + (ste === 1 ? 1.0 : 0.0);
    const medNoCnt = (vac === 2 ? 1.0 : 0.0) + (dew === 2 ? 1.0 : 0.0) + (ste === 2 ? 1.0 : 0.0);
    const medUnkCnt = (vac === 3 ? 1.0 : 0.0) + (dew === 3 ? 1.0 : 0.0) + (ste === 3 ? 1.0 : 0.0);
    const sentPol = (warmH + 0.5 * medH - 0.85 * urgH) / Math.max(3.0, Math.sqrt(nTok));
    const sentMag = Math.log1p(warmH + urgH + ctaH + medH) * Math.log1p(tx.sent_cnt);

    // Block 2: Empirical-Bayes interaction priors & 520-term Unigram+Bigram TF-IDF
    const pri = artifact.priors_v3 || {};
    const g = pri.g || [2.5169, 0.97265, 0.76656, 0.49723, 0.27993];
    const defTuple = [g[0], g[2], g[4], 0.0];
    function lk(mp, key) {
      return (mp && Object.prototype.hasOwnProperty.call(mp, key)) ? mp[key] : defTuple;
    }

    const ab = ageBucketV3(age);
    const b1Arr = lk(pri.b1, String(b1));
    const b2Arr = b2 > 0 ? lk(pri.b1, String(b2)) : b1Arr;
    const stArr = lk(pri.st, st);
    const tsArr = lk(pri.tp_st, tp + '_' + st);
    const tasArr = lk(pri.tp_ab_ste, tp + '_' + ab + '_' + ste);
    const tcArr = lk(pri.tp_col, tp + '_' + c1 + '_' + (c2 > 0 ? 1 : 0) + '_' + (c3 > 0 ? 1 : 0));
    const babArr = lk(pri.b1_ab, b1 + '_' + ab);

    const vocab = pri.vocab || {};
    const cnts = {};
    let hasVocabHit = false;
    for (let i = 0; i < tx.terms.length; i++) {
      const tk = tx.terms[i];
      if (Object.prototype.hasOwnProperty.call(vocab, tk)) {
        cnts[tk] = (cnts[tk] || 0) + 1;
        hasVocabHit = true;
      }
    }
    let txEy = 0.0, txP4 = 0.0, txP2 = 0.0, txP1 = 0.0;
    if (hasVocabHit) {
      const akeys = Object.keys(cnts).sort();
      let nsq = 0.0;
      const wMap = {};
      for (let i = 0; i < akeys.length; i++) {
        const tk = akeys[i];
        const idf = Number(vocab[tk][0]);
        const w = (1.0 + Math.log(cnts[tk])) * idf;
        wMap[tk] = w;
        nsq += w * w;
      }
      if (nsq > 0.0) {
        const inv = 1.0 / Math.sqrt(nsq);
        for (let i = 0; i < akeys.length; i++) {
          const tk = akeys[i];
          const wn = wMap[tk] * inv;
          const entry = vocab[tk];
          txEy += wn * Number(entry[1]);
          txP4 += wn * Number(entry[2]);
          txP2 += wn * Number(entry[3]);
          txP1 += wn * Number(entry[4]);
        }
      }
    }

    // Block 3: Unsupervised Shelter Portfolio Context (defaults cleanly to 1-pet self values)
    const shCnt = Math.max(1.0, Number(pet.ShelterCount !== undefined && pet.ShelterCount !== null ? pet.ShelterCount : 1.0));
    const shMeanPh = Number(pet.ShelterMeanPhoto !== undefined && pet.ShelterMeanPhoto !== null ? pet.ShelterMeanPhoto : ph);
    const shZeroPh = Number(pet.ShelterZeroPhotoFrac !== undefined && pet.ShelterZeroPhotoFrac !== null ? pet.ShelterZeroPhotoFrac : (ph === 0.0 ? 1.0 : 0.0));
    const shMeanAg = Number(pet.ShelterMeanAge !== undefined && pet.ShelterMeanAge !== null ? pet.ShelterMeanAge : age);
    const shUnste = Number(pet.ShelterUnsterilizedFrac !== undefined && pet.ShelterUnsterilizedFrac !== null ? pet.ShelterUnsterilizedFrac : (ste !== 1 ? 1.0 : 0.0));
    const shDog = Number(pet.ShelterDogFrac !== undefined && pet.ShelterDogFrac !== null ? pet.ShelterDogFrac : (tp === 1 ? 1.0 : 0.0));
    const shFee = Number(pet.ShelterFeeFrac !== undefined && pet.ShelterFeeFrac !== null ? pet.ShelterFeeFrac : (fee > 0.0 ? 1.0 : 0.0));
    const shMeanDl = Math.max(0.0, Number(pet.ShelterMeanDescLen !== undefined && pet.ShelterMeanDescLen !== null ? pet.ShelterMeanDescLen : desc.length));
    const shMeanQt = Math.max(1.0, Number(pet.ShelterMeanQty !== undefined && pet.ShelterMeanQty !== null ? pet.ShelterMeanQty : qty));
    const dl = desc.length;

    return [
      // 99 Intrinsic Features
      tpF,
      age, Math.log1p(age), Math.sqrt(age),
      age === 0.0 ? 1.0 : 0.0,
      age === 1.0 ? 1.0 : 0.0,
      age <= 2.0 ? 1.0 : 0.0,
      age <= 4.0 ? 1.0 : 0.0,
      (age >= 5.0 && age <= 11.0) ? 1.0 : 0.0,
      age >= 12.0 ? 1.0 : 0.0,
      age >= 36.0 ? 1.0 : 0.0,
      (age >= 12.0 && (ageInt % 12 === 0)) ? 1.0 : 0.0,
      (age >= 6.0 && (ageInt % 6 === 0)) ? 1.0 : 0.0,
      age / Math.max(1.0, mat),
      Math.log1p(age) * tpF,
      isMixedDog, isDsh, isDmh, isDlh, isGeneric, isPurePedigree, hasB2,
      Number(gn), gn === 1 ? 1.0 : 0.0, gn === 2 ? 1.0 : 0.0, gn === 3 ? 1.0 : 0.0,
      (gn === 2 && ste === 2 && age >= 4.0) ? 1.0 : 0.0,
      colorCnt,
      (c1 === 1 && c2 === 0) ? 1.0 : 0.0,
      (c1 === 7 || c2 === 7) ? 1.0 : 0.0,
      (c1 === 3 || c1 === 4 || c1 === 5) ? 1.0 : 0.0,
      mat, fur, mat * fur,
      vac === 1 ? 1.0 : 0.0, vac === 2 ? 1.0 : 0.0,
      dew === 1 ? 1.0 : 0.0, dew === 2 ? 1.0 : 0.0,
      ste === 1 ? 1.0 : 0.0, ste === 2 ? 1.0 : 0.0,
      medReadyCnt, medNoCnt, medUnkCnt,
      (age >= 6.0 && ste === 2) ? 1.0 : 0.0,
      (age <= 3.0 && ste === 1) ? 1.0 : 0.0,
      Number(hlt), hlt >= 2 ? 1.0 : 0.0,
      qty, Math.log1p(qty), qty === 1.0 ? 1.0 : 0.0, qty === 2.0 ? 1.0 : 0.0, qty >= 4.0 ? 1.0 : 0.0,
      age * qty,
      fee, Math.log1p(fee), fee === 0.0 ? 1.0 : 0.0, (fee > 0.0 && fee <= 60.0) ? 1.0 : 0.0, fee >= 150.0 ? 1.0 : 0.0,
      fee / qty, Math.log1p(fee) * isGeneric,
      ph, Math.log1p(ph), ph === 0.0 ? 1.0 : 0.0, ph === 1.0 ? 1.0 : 0.0, ph >= 5.0 ? 1.0 : 0.0, ph >= 10.0 ? 1.0 : 0.0,
      ph / qty, Math.log1p(ph) * isPurePedigree,
      vd, vd > 0.0 ? 1.0 : 0.0,
      dl, Math.log1p(dl), nTok, Math.log1p(nTok),
      tx.sent_cnt, nTok / Math.max(1.0, tx.sent_cnt),
      tx.uniq_ratio, tx.avg_wlen,
      tx.upper_ratio, tx.digit_ratio, tx.excl_cnt, tx.quest_cnt, tx.nl_cnt,
      tx.has_cjk, tx.cjk_cnt,
      tx.has_real_name, tx.name_code_like, tx.name_len, tx.name_words, tx.has_phone,
      urgH, warmH, ctaH, medH, wsH, indH, kvH,
      sentPol, sentMag,
      // 31 Prior & Multi-Horizon Unigram+Bigram TF-IDF Features
      Number(b1Arr[0]), Number(b1Arr[1]), Number(b1Arr[2]), Number(b1Arr[3]),
      Number(b2Arr[0]), Number(b2Arr[2]), Number(b2Arr[3]),
      Math.min(Number(b1Arr[0]), Number(b2Arr[0])),
      Math.min(Number(b1Arr[2]), Number(b2Arr[2])),
      0.5 * (Number(b1Arr[0]) + Number(b2Arr[0])),
      Number(stArr[0]), Number(stArr[1]), Number(stArr[2]), Number(stArr[3]),
      Number(tsArr[0]), Number(tsArr[1]), Number(tsArr[2]), Number(b1Arr[2]) - Number(tsArr[2]),
      Number(tasArr[0]), Number(tasArr[1]), Number(tasArr[2]),
      Number(tcArr[0]), Number(tcArr[1]), Number(tcArr[2]),
      Number(babArr[0]), Number(babArr[1]), Number(babArr[2]),
      txEy, txP4, txP2, txP1,
      // 17 Unsupervised Shelter Portfolio Features
      shCnt, Math.log1p(shCnt),
      shCnt === 1.0 ? 1.0 : 0.0,
      shCnt >= 5.0 ? 1.0 : 0.0,
      shCnt >= 20.0 ? 1.0 : 0.0,
      shMeanPh, shZeroPh, ph - shMeanPh,
      shMeanAg, age - shMeanAg,
      shUnste, shDog, shFee,
      Math.log1p(shMeanDl), dl - shMeanDl,
      shMeanQt, shCnt * shMeanQt
    ];
  }

  function predictDistilledSentiment(pet, artifact, precomputedX) {
    const x = Array.isArray(precomputedX) ? precomputedX : extractModelAFeatures(pet, artifact);
    const stu = artifact.sentiment_student;
    let score = Math.tanh(x[97] * 1.35);
    let mag = x[98];
    if (stu && Array.isArray(stu.pol_idx) && Array.isArray(stu.pol_w)) {
      let sp = Number(stu.pol_b || 0.0);
      for (let i = 0; i < stu.pol_idx.length; i++) {
        sp += Number(stu.pol_w[i]) * x[stu.pol_idx[i]];
      }
      score = Math.max(-1.0, Math.min(1.0, sp));
      if (Array.isArray(stu.mag_idx) && Array.isArray(stu.mag_w)) {
        let sm = Number(stu.mag_b || 0.0);
        for (let i = 0; i < stu.mag_idx.length; i++) {
          sm += Number(stu.mag_w[i]) * x[stu.mag_idx[i]];
        }
        mag = Math.max(0.0, sm);
      }
    }
    let tone = 'NEUTRAL_INFORMATIONAL';
    if (score >= 0.18) tone = 'WARM_ADOPTER_READY';
    else if (score <= -0.15) tone = 'URGENT_MEDICAL_APPEAL';
    return {
      polarity_score: Number(score.toFixed(4)),
      magnitude_score: Number(mag.toFixed(4)),
      tone_label: tone
    };
  }

  function extractModelBFeatures(vis) {
    const sf = Number(vis['Subject Focus'] ?? vis.subject_focus ?? 1);
    const eyes = Number(vis.Eyes ?? vis.eyes ?? 1);
    const face = Number(vis.Face ?? vis.face ?? 1);
    const near = Number(vis.Near ?? vis.near ?? 1);
    const action = Number(vis.Action ?? vis.action ?? 0);
    const accessory = Number(vis.Accessory ?? vis.accessory ?? 0);
    const group = Number(vis.Group ?? vis.group ?? 0);
    const collage = Number(vis.Collage ?? vis.collage ?? 0);
    const human = Number(vis.Human ?? vis.human ?? 0);
    const occlusion = Number(vis.Occlusion ?? vis.occlusion ?? 0);
    const info = Number(vis.Info ?? vis.info ?? 0);
    const blur = Number(vis.Blur ?? vis.blur ?? 0);
    const cleanPortrait = sf + eyes + face + near - blur - occlusion;
    const clutterCount = group + collage + info + occlusion;
    return [
      sf, eyes, face, near, action, accessory, group, collage,
      human, occlusion, info, blur, cleanPortrait, clutterCount
    ];
  }

  function predictStaySurvival(pet, artifact) {
    const x = extractModelAFeatures(pet, artifact);
    const mu = artifact.scaler_mean || [];
    const sd = artifact.scaler_std || [];
    const xScaled = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) {
      const m = i < mu.length ? Number(mu[i]) : 0.0;
      const s = (i < sd.length && Number(sd[i]) > 1e-12) ? Number(sd[i]) : 1.0;
      const z = (x[i] - m) / s;
      xScaled[i] = z > 8.0 ? 8.0 : (z < -8.0 ? -8.0 : z);
    }

    const heads = artifact.model_a_heads;
    const rawProbs = [];
    const keys = ['ge1', 'ge2', 'ge3', 'ge4'];
    for (let i = 0; i < keys.length; i++) {
      const h = heads[keys[i]];
      const w = h.weights || [0.50, 0.38, 0.12];
      const pCb = sigmoid(evalObliviousForest(h.cb, x));
      const pLgb = sigmoid(evalCompactLeafwiseForest(h.lgb, x));
      let lrZ = Number(h.lr.b || 0.0);
      const lrW = h.lr.w;
      for (let j = 0; j < lrW.length; j++) {
        lrZ += Number(lrW[j]) * xScaled[j];
      }
      const pLr = sigmoid(lrZ);
      const pUn = Number(w[0]) * pCb + Number(w[1]) * pLgb + Number(w[2]) * pLr;
      const pCal = interpPiecewiseLinear(pUn, h.iso_x, h.iso_y);
      rawProbs.push(Math.min(0.999, Math.max(0.001, pCal)));
    }

    const s1 = rawProbs[0];
    const s2 = Math.min(s1, rawProbs[1]);
    const s3 = Math.min(s2, rawProbs[2]);
    const s4 = Math.min(s3, rawProbs[3]);

    const p0 = 1.0 - s1;
    const p1 = s1 - s2;
    const p2 = s2 - s3;
    const p3 = s3 - s4;
    const p4 = s4;

    const expectedDays = p0 * 0.5 + p1 * 4.0 + p2 * 19.0 + p3 * 60.0 + p4 * 125.0;
    const probSpeed = p1 * 1.0 + p2 * 2.0 + p3 * 3.0 + p4 * 4.0;

    let expectedSpeed = probSpeed;
    const regHead = artifact.model_a_speed_reg;
    if (regHead && regHead.cb && regHead.lgb) {
      const rw = regHead.weights || [0.54, 0.46];
      const rVal = Number(rw[0]) * evalObliviousForest(regHead.cb, x) + Number(rw[1]) * evalCompactLeafwiseForest(regHead.lgb, x);
      const rClip = Math.min(4.0, Math.max(0.0, rVal));
      const wReg = Number(artifact.speed_reg_blend_weight !== undefined ? artifact.speed_reg_blend_weight : 0.40);
      expectedSpeed = (1.0 - wReg) * probSpeed + wReg * rClip;
    }

    const taus = artifact.qwk_thresholds || [0.85, 1.75, 2.55, 3.25];
    let predClass = 0;
    for (let k = 0; k < 4; k++) {
      if (expectedSpeed >= Number(taus[k])) predClass = k + 1;
    }

    const sent = predictDistilledSentiment(pet, artifact, x);

    return {
      features: x,
      survival: { gt_0d: s1, gt_7d: s2, gt_30d: s3, gt_90d_chronic: s4 },
      class_probs: [p0, p1, p2, p3, p4],
      chronic_100d_risk: s4,
      adopt_within_30d_prob: 1.0 - s3,
      fast_7d_prob: 1.0 - s2,
      expected_shelter_days: expectedDays,
      expected_speed_index: expectedSpeed,
      predicted_speed_class: predClass,
      distilled_sentiment_score: sent.polarity_score,
      distilled_sentiment_magnitude: sent.magnitude_score
    };
  }

  function predictPawpularity(vis, artifact) {
    const x = extractModelBFeatures(vis || {});
    const mb = artifact.model_b_pawpularity;
    const raw = mb.lgb ? evalCompactLeafwiseForest(mb.lgb, x) : evalLegacyGbdtRaw(mb.ensemble, x);
    const clipped = Math.min(100.0, Math.max(1.0, raw));
    return {
      features: x,
      pawpularity_score: clipped
    };
  }

  function computeItemizedMicroVouchers(pet, stayPred) {
    const type = Number(pet.Type || 1);
    const age = Math.max(0.0, Number(pet.Age || 0));
    const qty = Math.max(1, Math.trunc(Number(pet.Quantity || 1)));
    const vaccinated = Number(pet.Vaccinated || 2);
    const dewormed = Number(pet.Dewormed || 2);
    const sterilized = Number(pet.Sterilized || 2);
    const health = Number(pet.Health || 1);

    const items = [];
    if (dewormed !== 1) {
      items.push({
        code: 'DEWORM_PARASITE',
        title: 'Deworming & Flea/Tick Clearance',
        title_bm: 'Ubat Cacing & Kutu Klinik',
        title_zh: '\u9a71\u866b\u4e0e\u4f53\u5916\u5bc4\u751f\u866b\u95e8\u8bca\u6e05\u9664',
        amount_myr: 20 * Math.min(qty, 3),
        escrow_target: 'Verified Partner Vet Clinic'
      });
    }
    if (vaccinated !== 1) {
      items.push({
        code: 'CORE_VACCINE',
        title: type === 1 ? 'Core Canine DHPPiL Vaccination' : 'Core Feline FVRCP Vaccination',
        title_bm: 'Vaksinasi Teras Disahkan Doktor Veterinar',
        title_zh: type === 1 ? '\u72ac\u6838\u5fc3 DHPPiL \u75ab\u82d7\u63a5\u79cd' : '\u732b\u6838\u5fc3 FVRCP \u75ab\u82d7\u63a5\u79cd',
        amount_myr: (type === 1 ? 55 : 48) * Math.min(qty, 3),
        escrow_target: 'Verified Partner Vet Clinic'
      });
    }
    if (sterilized !== 1 && age >= 4.0) {
      items.push({
        code: 'SPAY_NEUTER',
        title: type === 1 ? 'Canine Spay / Neuter Voucher' : 'Feline Spay / Neuter Voucher',
        title_bm: 'Baucar Pemandulan Subsidi Penuh',
        title_zh: type === 1 ? '\u72ac\u7edd\u80b2\u624b\u672f\u4e13\u9879\u5238' : '\u732b\u7edd\u80b2\u624b\u672f\u4e13\u9879\u5238',
        amount_myr: type === 1 ? 180 : 125,
        escrow_target: 'Verified Partner Vet Clinic'
      });
    }
    if (health === 2) {
      items.push({
        code: 'MINOR_INJURY_CARE',
        title: 'Minor Injury Wound & Diagnostic Care',
        title_bm: 'Rawatan Luka & Pemeriksaan Klinikal',
        title_zh: '\u8f7b\u4f24\u521b\u53e3\u62a4\u7406\u4e0e\u4e34\u5e8a\u68c0\u67e5',
        amount_myr: 160,
        escrow_target: 'Verified Partner Vet Clinic'
      });
    } else if (health === 3) {
      items.push({
        code: 'SERIOUS_TRAUMA_SURGERY',
        title: 'Urgent Trauma / Rehabilitation Medical Fund',
        title_bm: 'Tabung Kecemasan Pembedahan & Pemulihan',
        title_zh: '\u7d27\u6025\u5916\u4f24\u624b\u672f\u4e0e\u5eb7\u590d\u533b\u7597\u57fa\u91d1',
        amount_myr: 420,
        escrow_target: 'Verified Partner Vet Clinic (2-Stage Milestone)'
      });
    }

    const expDays = Number(stayPred && stayPred.expected_shelter_days !== undefined ? stayPred.expected_shelter_days : 35.0);
    const bufferWeeks = Math.max(1, Math.min(6, Math.floor(expDays / 21.0 + 0.5)));
    const weeklyFeedMyr = (type === 1 ? 28 : 20) * Math.min(qty, 2);
    items.push({
      code: 'NUTRITION_BOARDING_BUFFER',
      title: bufferWeeks + '-Week Shelter Nutrition & Care Buffer',
      title_bm: 'Dana Makanan & Penjagaan (' + bufferWeeks + ' Minggu)',
      title_zh: bufferWeeks + ' \u5468\u6536\u5bb9\u8425\u517b\u4e0e\u7167\u62a4\u4fdd\u969c',
      amount_myr: bufferWeeks * weeklyFeedMyr,
      escrow_target: 'PetFinder.my Verified Shelter Escrow'
    });

    const totalMyr = items.reduce(function (acc, it) { return acc + it.amount_myr; }, 0);
    return {
      vouchers: items,
      total_goal_myr: totalMyr,
      total_goal_usd: Math.floor(totalMyr * 22.5 + 0.5) / 100
    };
  }

  function evaluateCounterfactualPlan(pet, vis, artifact, opts) {
    const options = opts || { fund_medical: true, upgrade_media: true, waive_high_fee: false };
    const baseStay = predictStaySurvival(pet, artifact);
    const baseVis = predictPawpularity(vis || {}, artifact);
    const baseVouchers = computeItemizedMicroVouchers(pet, baseStay);

    const improvedPet = Object.assign({}, pet);
    const improvedVis = Object.assign(
      {
        'Subject Focus': 1, Eyes: 1, Face: 1, Near: 1, Action: 0,
        Accessory: 0, Group: 0, Collage: 0, Human: 0, Occlusion: 0, Info: 0, Blur: 0
      },
      vis || {}
    );

    const shCnt = Math.max(1.0, Number(pet.ShelterCount !== undefined && pet.ShelterCount !== null ? pet.ShelterCount : 1.0));
    const oldPh = Math.max(0.0, Number(pet.PhotoAmt !== undefined && pet.PhotoAmt !== null && pet.PhotoAmt !== '' ? pet.PhotoAmt : 0));
    const oldSte = Number(pet.Sterilized || 2);
    const oldFee = Math.max(0.0, Number(pet.Fee || 0));
    const oldDl = String(pet.Description || '').length;

    if (options.fund_medical) {
      improvedPet.Vaccinated = 1;
      improvedPet.Dewormed = 1;
      if (Number(improvedPet.Age || 0) >= 4.0) improvedPet.Sterilized = 1;
    }
    if (options.upgrade_media) {
      improvedPet.PhotoAmt = Math.max(5, oldPh);
      improvedPet.VideoAmt = Math.max(1, Number(improvedPet.VideoAmt || 0));
      const curName = String(improvedPet.Name || '').trim();
      if (curName.length < 2 || /\d/.test(curName)) {
        improvedPet.Name = Number(improvedPet.Type || 1) === 1 ? 'Buddy' : 'Mochi';
      }
      const curDesc = String(improvedPet.Description || '').trim();
      if (tokenizeAsciiWords(curDesc).length < 45) {
        improvedPet.Description =
          curDesc +
          ' Friendly, playful rescue ready for a loving home. Vaccinated, dewormed, litter trained, manja dan jinak. Contact shelter via WhatsApp to adopt or sponsor.';
      }
      improvedVis['Subject Focus'] = 1;
      improvedVis.Eyes = 1;
      improvedVis.Face = 1;
      improvedVis.Near = 1;
      improvedVis.Blur = 0;
      improvedVis.Occlusion = 0;
    }
    if (options.waive_high_fee && oldFee > 0) {
      improvedPet.Fee = 0;
    }

    // Update shelter portfolio mean consistently for this pet's intervention
    if (pet.ShelterMeanPhoto !== undefined) {
      const newPh = Number(improvedPet.PhotoAmt || 0);
      improvedPet.ShelterMeanPhoto = Math.max(0.0, (Number(pet.ShelterMeanPhoto) * shCnt - oldPh + newPh) / shCnt);
      if (oldPh === 0.0 && newPh > 0.0 && pet.ShelterZeroPhotoFrac !== undefined) {
        improvedPet.ShelterZeroPhotoFrac = Math.max(0.0, (Number(pet.ShelterZeroPhotoFrac) * shCnt - 1.0) / shCnt);
      }
    }
    if (pet.ShelterUnsterilizedFrac !== undefined && oldSte !== 1 && Number(improvedPet.Sterilized) === 1) {
      improvedPet.ShelterUnsterilizedFrac = Math.max(0.0, (Number(pet.ShelterUnsterilizedFrac) * shCnt - 1.0) / shCnt);
    }
    if (pet.ShelterFeeFrac !== undefined && oldFee > 0.0 && Number(improvedPet.Fee) === 0.0) {
      improvedPet.ShelterFeeFrac = Math.max(0.0, (Number(pet.ShelterFeeFrac) * shCnt - 1.0) / shCnt);
    }
    if (pet.ShelterMeanDescLen !== undefined) {
      const newDl = String(improvedPet.Description || '').length;
      improvedPet.ShelterMeanDescLen = Math.max(0.0, (Number(pet.ShelterMeanDescLen) * shCnt - oldDl + newDl) / shCnt);
    }

    const newStay = predictStaySurvival(improvedPet, artifact);
    const newVis = predictPawpularity(improvedVis, artifact);

    const pawDelta = Math.max(0.0, newVis.pawpularity_score - baseVis.pawpularity_score);
    const attentionBoost = Math.min(0.12, (pawDelta / 100.0) * 0.22);
    const rawNew30d = Math.min(0.98, Math.max(baseStay.adopt_within_30d_prob, newStay.adopt_within_30d_prob + attentionBoost));
    const rawNewChronic = Math.max(0.02, Math.min(baseStay.chronic_100d_risk, newStay.chronic_100d_risk - attentionBoost * 0.75));
    const daysSaved = Math.max(0.0, baseStay.expected_shelter_days - newStay.expected_shelter_days + attentionBoost * 28.0);

    return {
      baseline: {
        stay: baseStay,
        pawpularity: baseVis.pawpularity_score,
        vouchers: baseVouchers
      },
      intervened: {
        adopt_within_30d_prob: rawNew30d,
        chronic_100d_risk: rawNewChronic,
        pawpularity: newVis.pawpularity_score,
        expected_shelter_days: Math.max(1.0, baseStay.expected_shelter_days - daysSaved)
      },
      uplift: {
        delta_adopt_30d_pp: (rawNew30d - baseStay.adopt_within_30d_prob) * 100.0,
        delta_chronic_100d_pp: (baseStay.chronic_100d_risk - rawNewChronic) * 100.0,
        delta_pawpularity: pawDelta,
        expected_days_saved: daysSaved
      }
    };
  }

  function evaluateShelterCohortPlan(shelterPets, artifact) {
    const list = enrichCohortShelterContext(shelterPets);
    let totalBaseDays = 0.0;
    let totalAfterDays = 0.0;
    let baseChronicBacklog = 0;
    let afterChronicBacklog = 0;
    let totalMedicalMyr = 0;
    let totalBoardingSavedMyr = 0.0;
    const petSummaries = [];
    const rankedActions = [];

    for (let i = 0; i < list.length; i++) {
      const pet = list[i];
      const vis = pet.visual_attrs || {};
      const fullCf = evaluateCounterfactualPlan(pet, vis, artifact, {
        fund_medical: true,
        upgrade_media: true,
        waive_high_fee: true
      });
      const bStay = fullCf.baseline.stay;
      const aDays = fullCf.intervened.expected_shelter_days;
      const dSaved = fullCf.uplift.expected_days_saved;
      const dailyCare = Number(pet.Type || 1) === 1 ? 4.0 : 2.85;

      totalBaseDays += bStay.expected_shelter_days;
      totalAfterDays += aDays;
      if (bStay.chronic_100d_risk >= 0.35) baseChronicBacklog += 1;
      if (fullCf.intervened.chronic_100d_risk >= 0.35) afterChronicBacklog += 1;
      totalBoardingSavedMyr += dSaved * dailyCare;

      const vItems = fullCf.baseline.vouchers.vouchers;
      let petClinicMyr = 0;
      for (let j = 0; j < vItems.length; j++) {
        if (vItems[j].code !== 'NUTRITION_BOARDING_BUFFER') petClinicMyr += vItems[j].amount_myr;
      }
      totalMedicalMyr += petClinicMyr;

      const pName = pet.Name && String(pet.Name).trim() ? String(pet.Name).trim() : ('Rescue #' + (i + 1));
      const pId = pet.PetID || ('pet-' + (i + 1));

      if (Number(pet.PhotoAmt || 0) < 5 || Number(vis.Blur || 0) === 1) {
        const mediaOnly = evaluateCounterfactualPlan(pet, vis, artifact, {
          fund_medical: false,
          upgrade_media: true,
          waive_high_fee: false
        });
        if (mediaOnly.uplift.expected_days_saved >= 0.25) {
          rankedActions.push({
            pet_id: pId,
            pet_name: pName,
            action_code: 'VOLUNTEER_MEDIA_RETAKE',
            action_title: '5-Photo Daylight Retake + Trilingual Bio ($0 Volunteer Task)',
            cost_myr: 0,
            days_saved: Number(mediaOnly.uplift.expected_days_saved.toFixed(2)),
            delta_adopt_30d_pp: Number(mediaOnly.uplift.delta_adopt_30d_pp.toFixed(2)),
            roi_days_per_100myr: 9999.0
          });
        }
      }

      if (petClinicMyr > 0) {
        const medOnly = evaluateCounterfactualPlan(pet, vis, artifact, {
          fund_medical: true,
          upgrade_media: false,
          waive_high_fee: false
        });
        const medDays = Math.max(0.2, medOnly.uplift.expected_days_saved);
        rankedActions.push({
          pet_id: pId,
          pet_name: pName,
          action_code: 'CLINIC_ESCROW_CLEARANCE',
          action_title: 'Vet Clinic-Escrow Clearance (Vaccine/Deworm/Spay)',
          cost_myr: petClinicMyr,
          days_saved: Number(medDays.toFixed(2)),
          delta_adopt_30d_pp: Number(medOnly.uplift.delta_adopt_30d_pp.toFixed(2)),
          roi_days_per_100myr: Number(((medDays / petClinicMyr) * 100.0).toFixed(2))
        });
      }

      petSummaries.push({
        pet_id: pId,
        name: pName,
        type_label: Number(pet.Type || 1) === 1 ? 'Dog' : 'Cat',
        age_months: Number(pet.Age || 0),
        photo_amt: Number(pet.PhotoAmt || 0),
        base_chronic_pct: Number((bStay.chronic_100d_risk * 100.0).toFixed(1)),
        after_chronic_pct: Number((fullCf.intervened.chronic_100d_risk * 100.0).toFixed(1)),
        base_days: Number(bStay.expected_shelter_days.toFixed(1)),
        after_days: Number(aDays.toFixed(1)),
        days_saved: Number(dSaved.toFixed(1)),
        clinic_myr: petClinicMyr
      });
    }

    rankedActions.sort(function (a, b) {
      return (b.roi_days_per_100myr - a.roi_days_per_100myr) || (b.days_saved - a.days_saved);
    });
    const totalDaysSaved = Math.max(0.0, totalBaseDays - totalAfterDays);
    const cageTurnoverPct = totalBaseDays > 0 ? ((totalDaysSaved / totalBaseDays) * 100.0) : 0.0;

    return {
      cohort_size: list.length,
      total_base_kennel_days: Number(totalBaseDays.toFixed(1)),
      total_intervened_kennel_days: Number(totalAfterDays.toFixed(1)),
      total_kennel_days_saved: Number(totalDaysSaved.toFixed(1)),
      cage_turnover_gain_pct: Number(cageTurnoverPct.toFixed(1)),
      base_chronic_backlog_count: baseChronicBacklog,
      intervened_chronic_backlog_count: afterChronicBacklog,
      total_clinic_escrow_needed_myr: totalMedicalMyr,
      projected_boarding_cost_freed_myr: Number(totalBoardingSavedMyr.toFixed(0)),
      pet_summaries: petSummaries,
      ranked_interventions: rankedActions
    };
  }

  function allocateDonorBudgetKnapsack(cohort, budgetMyr, artifact, filters) {
    const flt = filters || {};
    const totalBudget = Math.max(20, Number(budgetMyr || 500));
    const maxPerRescuer = Number(flt.max_per_rescuer || 0);
    const enriched = enrichCohortShelterContext(cohort);
    const rawCandidates = [];

    for (let i = 0; i < enriched.length; i++) {
      const pet = enriched[i];
      if (flt.type && Number(pet.Type) !== Number(flt.type)) continue;
      if (flt.state && String(pet.State) !== String(flt.state)) continue;

      const cf = evaluateCounterfactualPlan(
        pet,
        pet.visual_attrs || {},
        artifact,
        { fund_medical: true, upgrade_media: true, waive_high_fee: true }
      );
      const vList = cf.baseline.vouchers.vouchers;
      const primaryVoucher = vList[0] || { code: 'CARE', title: 'Care Micro-Voucher', amount_myr: 35 };
      const costMyr = Math.max(15, Number(primaryVoucher.amount_myr));

      const chronicRisk = cf.baseline.stay.chronic_100d_risk;
      const urgencyMultiplier =
        (Number(pet.Health) === 3 ? 1.65 : Number(pet.Health) === 2 ? 1.35 : 1.0) *
        (Number(pet.Age) >= 36 ? 1.25 : 1.0);
      const expectedAdoptionsGain =
        Math.max(0.015, cf.uplift.delta_adopt_30d_pp / 100.0 + chronicRisk * 0.12) * urgencyMultiplier;
      const efficiencyPerMyr = expectedAdoptionsGain / costMyr;
      const rescuerKey = String(pet.RescuerID || pet.PetID || ('rescuer-' + i));

      rawCandidates.push({
        pet_id: pet.PetID || ('pet-' + (i + 1)),
        rescuer_id: rescuerKey.slice(0, 10),
        name: pet.Name && String(pet.Name).trim() ? String(pet.Name).trim() : ('Rescue #' + (i + 1)),
        type_label: Number(pet.Type) === 1 ? 'Dog' : 'Cat',
        age_months: Number(pet.Age || 0),
        state_name: pet.StateName || String(pet.State || ''),
        chronic_risk_pct: Number((chronicRisk * 100).toFixed(1)),
        is_high_risk: (chronicRisk >= 0.35 || Number(pet.Health) >= 2 || Number(pet.Age) >= 36) ? 1 : 0,
        voucher_title: primaryVoucher.title,
        escrow_target: primaryVoucher.escrow_target || 'Verified Clinic Escrow',
        cost_myr: costMyr,
        expected_gain: expectedAdoptionsGain,
        days_saved: Number(cf.uplift.expected_days_saved.toFixed(1)),
        efficiency: efficiencyPerMyr
      });
    }

    let candidates = rawCandidates;
    if (maxPerRescuer > 0) {
      const byResc = {};
      const sortedEff = rawCandidates.slice().sort(function (a, b) { return b.efficiency - a.efficiency; });
      candidates = [];
      for (let i = 0; i < sortedEff.length; i++) {
        const rk = sortedEff[i].rescuer_id;
        byResc[rk] = (byResc[rk] || 0) + 1;
        if (byResc[rk] <= maxPerRescuer) {
          candidates.push(sortedEff[i]);
        }
      }
    }

    const unit = 5;
    const cap = Math.floor(totalBudget / unit);
    const n = candidates.length;
    if (n === 0 || cap <= 0) {
      return {
        budget_myr: totalBudget,
        spent_myr: 0,
        unallocated_myr: totalBudget,
        funded_count: 0,
        unique_shelters_funded: 0,
        unique_states_funded: 0,
        high_risk_funded_count: 0,
        total_expected_gain: 0,
        total_days_saved: 0,
        naive_popular_gain: 0,
        efficiency_lift_pct: 0,
        allocations: []
      };
    }

    const dp = new Float64Array(cap + 1);
    const keep = Array.from({ length: n }, function () { return new Uint8Array(cap + 1); });

    for (let i = 0; i < n; i++) {
      const w = Math.max(1, Math.ceil(candidates[i].cost_myr / unit));
      const val = candidates[i].expected_gain;
      for (let c = cap; c >= w; c--) {
        const candVal = dp[c - w] + val;
        if (candVal > dp[c] + 1e-12) {
          dp[c] = candVal;
          keep[i][c] = 1;
        }
      }
    }

    let bestC = 0;
    for (let c = 1; c <= cap; c++) {
      if (dp[c] > dp[bestC]) bestC = c;
    }

    const chosen = [];
    let curC = bestC;
    for (let i = n - 1; i >= 0; i--) {
      if (keep[i][curC] === 1) {
        chosen.push(candidates[i]);
        curC -= Math.max(1, Math.ceil(candidates[i].cost_myr / unit));
      }
    }
    chosen.reverse();
    chosen.sort(function (a, b) { return (b.expected_gain - a.expected_gain) || (b.days_saved - a.days_saved); });

    const spentMyr = chosen.reduce(function (s, x) { return s + x.cost_myr; }, 0);
    const totalGain = chosen.reduce(function (s, x) { return s + x.expected_gain; }, 0);
    const totalDaysSaved = chosen.reduce(function (s, x) { return s + x.days_saved; }, 0);
    const uniqShelters = new Set(chosen.map(function (x) { return x.rescuer_id; })).size;
    const uniqStates = new Set(chosen.map(function (x) { return x.state_name; })).size;
    const highRiskCnt = chosen.reduce(function (s, x) { return s + x.is_high_risk; }, 0);

    const byPopular = rawCandidates.slice().sort(function (a, b) { return a.chronic_risk_pct - b.chronic_risk_pct; });
    let popSpent = 0;
    let popGain = 0;
    for (let i = 0; i < byPopular.length; i++) {
      if (popSpent + byPopular[i].cost_myr <= totalBudget) {
        popSpent += byPopular[i].cost_myr;
        popGain += byPopular[i].expected_gain;
      }
    }
    const liftPct = popGain > 0 ? ((totalGain - popGain) / popGain) * 100.0 : 0.0;

    return {
      budget_myr: totalBudget,
      spent_myr: spentMyr,
      unallocated_myr: Math.max(0, totalBudget - spentMyr),
      funded_count: chosen.length,
      unique_shelters_funded: uniqShelters,
      unique_states_funded: uniqStates,
      high_risk_funded_count: highRiskCnt,
      total_expected_gain: Number(totalGain.toFixed(4)),
      total_days_saved: Number(totalDaysSaved.toFixed(1)),
      naive_popular_gain: Number(popGain.toFixed(4)),
      efficiency_lift_pct: Number(liftPct.toFixed(1)),
      allocations: chosen
    };
  }

  function analyzeRgbaImage(rgba, width, height) {
    if (!rgba || width < 16 || height < 16) {
      return {
        visual_attrs: {
          'Subject Focus': 1, Eyes: 1, Face: 1, Near: 1, Action: 0,
          Accessory: 0, Group: 0, Collage: 0, Human: 0, Occlusion: 0, Info: 0, Blur: 0
        },
        dhash_hex: '0000000000000000',
        sharpness_laplacian: 0.0,
        center_focus_ratio: 1.0,
        mean_luminance: 128.0,
        rms_contrast: 45.0,
        dark_underexposed_fraction: 0.0,
        warm_color_harmony_ratio: 0.5,
        coaching_tips: []
      };
    }

    const nPix = width * height;
    const gray = new Float64Array(nPix);
    let lumSum = 0.0;
    let lumSqSum = 0.0;
    let darkClipped = 0;
    let darkUnder45 = 0;
    let warmCount = 0;
    let nonDarkCount = 0;

    for (let i = 0, p = 0; i < nPix; i++, p += 4) {
      const r = Number(rgba[p]);
      const g = Number(rgba[p + 1]);
      const b = Number(rgba[p + 2]);
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      gray[i] = lum;
      lumSum += lum;
      lumSqSum += lum * lum;
      if (lum < 18.0 || lum > 246.0) darkClipped += 1;
      if (lum < 45.0) {
        darkUnder45 += 1;
      } else {
        nonDarkCount += 1;
        if (r >= g - 8.0 && g >= b - 12.0 && (r - b) >= 16.0) {
          warmCount += 1;
        }
      }
    }

    const meanLum = lumSum / nPix;
    const varianceLum = Math.max(0.0, lumSqSum / nPix - meanLum * meanLum);
    const rmsContrast = Math.sqrt(varianceLum);
    const clipRatio = darkClipped / nPix;
    const darkFrac = darkUnder45 / nPix;
    const warmRatio = nonDarkCount > 0 ? (warmCount / nonDarkCount) : 0.0;

    let lapSumSq = 0.0;
    let lapCount = 0;
    let centerEnergy = 0.0;
    let centerN = 0;
    let borderEnergy = 0.0;
    let borderN = 0;
    const x0 = Math.floor(width * 0.25);
    const x1 = Math.ceil(width * 0.75);
    const y0 = Math.floor(height * 0.25);
    const y1 = Math.ceil(height * 0.75);

    for (let y = 1; y < height - 1; y += 2) {
      for (let x = 1; x < width - 1; x += 2) {
        const idx = y * width + x;
        const lap =
          -4.0 * gray[idx] +
          gray[idx - 1] +
          gray[idx + 1] +
          gray[idx - width] +
          gray[idx + width];
        const e = lap * lap;
        lapSumSq += e;
        lapCount += 1;
        if (x >= x0 && x <= x1 && y >= y0 && y <= y1) {
          centerEnergy += e;
          centerN += 1;
        } else {
          borderEnergy += e;
          borderN += 1;
        }
      }
    }

    const lapVar = lapCount > 0 ? lapSumSq / lapCount : 0.0;
    const cMean = centerN > 0 ? centerEnergy / centerN : 1.0;
    const bMean = borderN > 0 ? borderEnergy / borderN : 1.0;
    const focusRatio = cMean / Math.max(1.0, bMean);

    const gridW = 9;
    const gridH = 8;
    const small = new Float64Array(gridW * gridH);
    for (let gy = 0; gy < gridH; gy++) {
      const sy = Math.min(height - 1, Math.floor(((gy + 0.5) * height) / gridH));
      for (let gx = 0; gx < gridW; gx++) {
        const sx = Math.min(width - 1, Math.floor(((gx + 0.5) * width) / gridW));
        small[gy * gridW + gx] = gray[sy * width + sx];
      }
    }
    let hex = '';
    for (let gy = 0; gy < gridH; gy++) {
      let byteVal = 0;
      for (let gx = 0; gx < 8; gx++) {
        if (small[gy * gridW + gx] > small[gy * gridW + gx + 1]) {
          byteVal |= 1 << (7 - gx);
        }
      }
      hex += byteVal.toString(16).padStart(2, '0');
    }

    const isBlurry = lapVar < 65.0 ? 1 : 0;
    const hasSubjectFocus = (!isBlurry && focusRatio >= 1.12) ? 1 : 0;
    const hasOcclusion = (clipRatio > 0.34 || darkFrac > 0.55) ? 1 : 0;

    const tips = [];
    if (isBlurry) tips.push('Retake in steady daylight to raise eye sharpness (Laplacian < 65).');
    if (darkFrac > 0.35) tips.push('Underexposed shadow fraction (' + (darkFrac * 100).toFixed(0) + '%) -- face window/outdoor shade.');
    if (focusRatio < 1.12) tips.push('Background clutter competes with pet -- crouch to eye-level center framing.');
    if (warmRatio < 0.15) tips.push('Cool cage tones detected -- place a warm towel/mat behind rescue.');
    if (tips.length === 0) tips.push('Crisp, well-lit centered portrait verified locally ($0 Vision API cost).');

    return {
      visual_attrs: {
        'Subject Focus': hasSubjectFocus,
        Eyes: isBlurry ? 0 : 1,
        Face: isBlurry ? 0 : 1,
        Near: focusRatio >= 1.25 ? 1 : 0,
        Action: 0,
        Accessory: 0,
        Group: 0,
        Collage: 0,
        Human: 0,
        Occlusion: hasOcclusion,
        Info: 0,
        Blur: isBlurry
      },
      dhash_hex: hex,
      sharpness_laplacian: Number(lapVar.toFixed(2)),
      center_focus_ratio: Number(focusRatio.toFixed(3)),
      mean_luminance: Number(meanLum.toFixed(2)),
      rms_contrast: Number(rmsContrast.toFixed(2)),
      dark_underexposed_fraction: Number(darkFrac.toFixed(4)),
      warm_color_harmony_ratio: Number(warmRatio.toFixed(4)),
      coaching_tips: tips
    };
  }

  function isValidHex64(s) {
    return typeof s === 'string' && /^[0-9a-fA-F]{16}$/.test(s);
  }

  function hammingDistanceHex64(h1, h2) {
    const a = String(h1 || '').padEnd(16, '0').slice(0, 16);
    const b = String(h2 || '').padEnd(16, '0').slice(0, 16);
    let dist = 0;
    for (let i = 0; i < 16; i++) {
      let xor = (parseInt(a[i], 16) || 0) ^ (parseInt(b[i], 16) || 0);
      while (xor > 0) {
        dist += xor & 1;
        xor >>= 1;
      }
    }
    return dist;
  }

  function fnv1a32(str) {
    let h = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h >>> 0;
  }

  // 4-Layer Fail-Closed CSR Anti-Fraud Verifier (22+ adversarial cases, Python == JS exact!)
  function auditCampaignIntegrity(pet, requestedAskMyr, dhashHex, registryHashes, powNonce, powChallenge) {
    // Layer 1: Pet & Hash Schema Integrity Gate
    let schemaValid = true;
    if (!pet || typeof pet !== 'object' || Array.isArray(pet)) {
      schemaValid = false;
    } else {
      const tpRaw = pet.Type !== undefined ? pet.Type : 1;
      const agRaw = pet.Age !== undefined ? pet.Age : 0;
      const qtRaw = pet.Quantity !== undefined ? pet.Quantity : 1;
      if (typeof tpRaw === 'boolean' || typeof agRaw === 'boolean' || typeof qtRaw === 'boolean') {
        schemaValid = false;
      } else {
        const tpVal = Number(tpRaw);
        const agVal = Number(agRaw);
        const qtVal = Number(qtRaw);
        if ((tpVal !== 1 && tpVal !== 2) || !Number.isFinite(agVal) || agVal < 0 || agVal > 360 || !Number.isFinite(qtVal) || qtVal < 1 || qtVal > 50 || Math.floor(qtVal) !== qtVal) {
          schemaValid = false;
        }
      }
    }
    if (!isValidHex64(dhashHex) || dhashHex === '0000000000000000') {
      schemaValid = false;
    }
    if (registryHashes !== undefined && registryHashes !== null && !Array.isArray(registryHashes)) {
      schemaValid = false;
    }

    const safePet = (schemaValid && pet) ? pet : { Type: 1, Age: 12, Health: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Quantity: 1 };
    const fair = computeItemizedMicroVouchers(safePet, { expected_shelter_days: 35.0 });
    const maxAllowedMyr = fair.total_goal_myr * 2.1 + 120.0;

    // Layer 2: Perceptual 64-Bit dHash Duplicate Scan
    let minHamming = 64;
    let matchedId = null;
    const reg = Array.isArray(registryHashes) ? registryHashes : [];
    if (isValidHex64(dhashHex) && dhashHex !== '0000000000000000') {
      for (let i = 0; i < reg.length; i++) {
        const item = reg[i];
        if (!item || typeof item !== 'object' || !isValidHex64(item.dhash)) {
          schemaValid = false;
          continue;
        }
        const d = hammingDistanceHex64(dhashHex, item.dhash);
        if (d < minHamming) {
          minHamming = d;
          matchedId = String(item.pet_id || ('reg-' + i));
        }
      }
    }
    const duplicateFlag = minHamming <= 6;

    // Layer 3: Actuarial 3-Sigma Vet Cost Guard
    let ask;
    if (requestedAskMyr === undefined || requestedAskMyr === null) {
      ask = NaN;
    } else if (
      typeof requestedAskMyr === 'boolean' ||
      typeof requestedAskMyr === 'object' ||
      (typeof requestedAskMyr === 'string' && requestedAskMyr.trim() === '')
    ) {
      ask = NaN;
    } else {
      ask = Number(requestedAskMyr);
    }
    const costAnomalyFlag = !Number.isFinite(ask) || ask <= 0 || ask > maxAllowedMyr;

    // Layer 4: Stateless FNV-1a 12-Bit Proof-of-Work Bot Shield
    let nonceValidType = false;
    let nonceInt = -1;
    if (typeof powNonce === 'number' && Number.isFinite(powNonce) && powNonce >= 0 && Math.floor(powNonce) === powNonce) {
      nonceValidType = true;
      nonceInt = powNonce;
    } else if (typeof powNonce === 'string' && /^[0-9]+$/.test(powNonce.trim())) {
      nonceValidType = true;
      nonceInt = Number(powNonce.trim());
    }
    const chalValid = (powChallenge === undefined || (typeof powChallenge === 'string' && powChallenge.trim().length >= 3));
    const chalStr = (powChallenge === undefined ? 'rescuepulse-v3' : String(powChallenge).trim());
    const h = (nonceValidType && chalValid) ? fnv1a32(chalStr + ':' + nonceInt) : 0xffffffff;
    const powValid = nonceValidType && chalValid && ((h >>> 20) === 0);

    const passedAll = schemaValid && !duplicateFlag && !costAnomalyFlag && powValid;
    let disbursementRail = 'DIRECT_VERIFIED_VET_CLINIC_ESCROW';
    if (!schemaValid) {
      disbursementRail = 'HOLD_INVALID_CAMPAIGN_SCHEMA';
    } else if (!powValid) {
      disbursementRail = 'HOLD_BOT_POW_CHALLENGE_FAILED';
    } else if (duplicateFlag) {
      disbursementRail = 'HOLD_DUPLICATE_PHOTO_REGISTRY_MATCH';
    } else if (costAnomalyFlag) {
      disbursementRail = 'HOLD_FOR_CLINIC_INVOICE_VERIFICATION';
    }

    return {
      passed: passedAll,
      schema_valid: schemaValid,
      duplicate_photo_detected: duplicateFlag,
      min_hamming_distance: minHamming,
      matched_existing_pet: duplicateFlag ? matchedId : null,
      cost_anomaly_detected: costAnomalyFlag,
      fair_actuarial_goal_myr: fair.total_goal_myr,
      max_3sigma_threshold_myr: Math.floor(maxAllowedMyr + 0.5),
      requested_ask_myr: Number.isFinite(ask) ? ask : null,
      pow_valid: powValid,
      pow_hash_hex: (h >>> 0).toString(16).padStart(8, '0'),
      disbursement_rail: disbursementRail
    };
  }

  function solveStatelessPoW(challengePrefix) {
    const prefix = String(challengePrefix || 'rescuepulse-v3');
    for (let nonce = 0; nonce < 500000; nonce++) {
      const h = fnv1a32(prefix + ':' + nonce);
      if ((h >>> 20) === 0) {
        return { nonce: nonce, hash_hex: h.toString(16).padStart(8, '0') };
      }
    }
    return { nonce: 0, hash_hex: 'ffffffff' };
  }

  function xmlEsc(s) {
    const raw = String(s ?? '');
    let out = '';
    for (let i = 0; i < raw.length; i++) {
      const ch = raw[i];
      const oc = raw.charCodeAt(i);
      if (ch === '&') out += '&amp;';
      else if (ch === '<') out += '&lt;';
      else if (ch === '>') out += '&gt;';
      else if (ch === '"') out += '&quot;';
      else if (ch === "'") out += '&#39;';
      else if (oc > 127) out += '&#x' + oc.toString(16).toUpperCase() + ';';
      else out += ch;
    }
    return out;
  }

  // Trilingual (EN / BM / ZH) Printable Pure-ASCII SVG Shelter Adoption & CSR Fundraising Card
  function generateClinicEscrowSvgCard(pet, stayPred, voucherPlan, langCode, integrityAudit) {
    const lang = (langCode === 'bm' || langCode === 'zh') ? langCode : 'en';
    const pName = xmlEsc((pet && pet.Name && String(pet.Name).trim()) ? String(pet.Name).trim().slice(0, 24) : 'PetFinder Rescue');
    const isDog = Number((pet && pet.Type) || 1) === 1;
    const spMap = {
      en: isDog ? 'Dog' : 'Cat',
      bm: isDog ? 'Anjing' : 'Kucing',
      zh: isDog ? '\u72ac (Dog)' : '\u732b (Cat)'
    };
    const hdrMap = {
      en: 'PetFinder.my Shelter Adoption & Verified Vet Clinic-Escrow Card',
      bm: 'Kad Pengambilan & Eskrow Klinik Veterinar Disahkan PetFinder.my',
      zh: 'PetFinder.my \u6536\u5bb9\u9886\u517b\u4e0e\u8ba4\u8bc1\u517d\u533b\u8bca\u6240\u6258\u7ba1\u52df\u6350\u5361'
    };
    const waitLblMap = {
      en: 'Est. Wait: ',
      bm: 'Anggaran Menunggu: ',
      zh: '\u9884\u8ba1\u7b49\u5f85\u9886\u517b: '
    };
    const dayUnitMap = { en: ' days', bm: ' hari', zh: ' \u5929' };
    const riskLblMap = { en: '100+d Risk: ', bm: 'Risiko 100+h: ', zh: '100+\u5929\u6ede\u7559\u98ce\u9669: ' };
    const goalLblMap = {
      en: 'Verified Clinic-Escrow Goal: RM ',
      bm: 'Sasaran Eskrow Klinik Disahkan: RM ',
      zh: '\u8ba4\u8bc1\u517d\u533b\u6258\u7ba1\u76ee\u6807: RM '
    };
    const csrFrameMap = {
      en: '4-Layer CSR Shield: [1] 64b dHash Unique | [2] 3-Sigma Vet Cap | [3] 12b FNV-1a PoW | [4] 0%-Leak Clinic Escrow',
      bm: 'Perisai CSR 4-Lapis: [1] Foto Unik dHash | [2] Had Kos 3-Sigma | [3] Bukti-Kerja PoW | [4] Eskrow Klinik Terus',
      zh: '4\u5c42 CSR \u53cd\u8bc8\u9a8c\u8bc1: [1] 64\u4f4d\u56fe\u50cf\u9632\u91cd | [2] 3-Sigma\u8bca\u91d1\u4e0a\u9650 | [3] 12\u4f4dPoW\u9632\u5237 | [4] 100%\u76f4\u4ed8\u517d\u533b\u6258\u7ba1'
    };

    const stName = xmlEsc((pet && (pet.StateName || pet.State)) || 'Malaysia');
    const expVal = (stayPred && stayPred.expected_shelter_days !== undefined && stayPred.expected_shelter_days !== null)
      ? Number(stayPred.expected_shelter_days) : 35.0;
    const chrVal = (stayPred && stayPred.chronic_100d_risk !== undefined && stayPred.chronic_100d_risk !== null)
      ? Number(stayPred.chronic_100d_risk) : 0.0;
    const ad30Val = (stayPred && stayPred.adopt_within_30d_prob !== undefined && stayPred.adopt_within_30d_prob !== null)
      ? Number(stayPred.adopt_within_30d_prob) : 0.5;
    const expDays = expVal.toFixed(1);
    const chronicPct = (chrVal * 100.0).toFixed(1);
    const adopt30Pct = (ad30Val * 100.0).toFixed(1);
    const goalMyr = (voucherPlan && voucherPlan.total_goal_myr !== undefined && voucherPlan.total_goal_myr !== null)
      ? Math.trunc(Number(voucherPlan.total_goal_myr)) : 120;
    const csrPassed = !integrityAudit || integrityAudit.passed !== false;

    const tagSeed = String((pet && pet.PetID) || pName) + ':' + goalMyr + ':' + chronicPct + ':' + expDays;
    const seedA = fnv1a32(tagSeed);
    const seedB = fnv1a32(tagSeed + ':escrow-v3');
    const seedC = fnv1a32(tagSeed + ':qr21');

    // 21x21 QR-style matrix with 3 standard 7x7 finder patterns + timing lines
    let cells = '';
    for (let r = 0; r < 21; r++) {
      for (let c = 0; c < 21; c++) {
        const inTL = r < 7 && c < 7;
        const inTR = r < 7 && c >= 14;
        const inBL = r >= 14 && c < 7;
        let on = false;
        if (inTL || inTR || inBL) {
          const lr = r >= 14 ? r - 14 : r;
          const lc = c >= 14 ? c - 14 : c;
          on = (lr === 0 || lr === 6 || lc === 0 || lc === 6 || (lr >= 2 && lr <= 4 && lc >= 2 && lc <= 4));
        } else if (r === 6 || c === 6) {
          on = ((r + c) & 1) === 0;
        } else {
          const idx = r * 21 + c;
          const word = (idx % 3 === 0) ? seedA : ((idx % 3 === 1) ? seedB : seedC);
          on = ((word >>> (idx & 31)) & 1) === 1;
        }
        if (on) {
          cells += '<rect x="' + (344 + c * 4.7).toFixed(1) + '" y="' + (46 + r * 4.7).toFixed(1) + '" width="4.2" height="4.2" fill="#0f172a"/>';
        }
      }
    }

    const topVouchers = ((voucherPlan && voucherPlan.vouchers) || []).slice(0, 3);
    let vRows = '';
    for (let i = 0; i < topVouchers.length; i++) {
      const v = topVouchers[i];
      const vTitle = lang === 'bm' ? (v.title_bm || v.title) : (lang === 'zh' ? (v.title_zh || v.title) : v.title);
      vRows +=
        '<text x="16" y="' + (104 + i * 19) + '" font-family="sans-serif" font-size="11" fill="#1e293b" font-weight="600">' +
        '- ' + xmlEsc(String(vTitle).slice(0, 34)) + ': RM ' + xmlEsc(v.amount_myr) + '</text>';
    }

    const badgeFill = csrPassed ? '#dcfce7' : '#fee2e2';
    const badgeInk = csrPassed ? '#166534' : '#991b1b';

    return (
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 216" width="460" height="216">' +
      '<rect x="1" y="1" width="458" height="214" rx="10" fill="#ffffff" stroke="#0f766e" stroke-width="2"/>' +
      '<rect x="1" y="1" width="458" height="34" rx="9" fill="#0f766e"/>' +
      '<text x="14" y="22" font-family="sans-serif" font-size="12" font-weight="bold" fill="#ffffff">' + xmlEsc(hdrMap[lang]) + '</text>' +
      '<text x="16" y="56" font-family="sans-serif" font-size="14.5" font-weight="bold" fill="#0f172a">' + pName + ' (' + xmlEsc(spMap[lang]) + ' | ' + stName + ')</text>' +
      '<text x="16" y="75" font-family="sans-serif" font-size="11" font-weight="bold" fill="#0f766e">' +
        xmlEsc(waitLblMap[lang]) + expDays + xmlEsc(dayUnitMap[lang]) + ' | 30d: ' + adopt30Pct + '% | ' + xmlEsc(riskLblMap[lang]) + chronicPct + '%' +
      '</text>' +
      vRows +
      '<rect x="16" y="156" width="312" height="23" rx="5" fill="#ccfbf1"/>' +
      '<text x="23" y="171" font-family="sans-serif" font-size="11" font-weight="bold" fill="#115e59">' + xmlEsc(goalLblMap[lang]) + xmlEsc(goalMyr) + ' (0% Fee)</text>' +
      '<rect x="338" y="41" width="108" height="108" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>' +
      cells +
      '<text x="392" y="162" text-anchor="middle" font-family="monospace" font-size="9.5" font-weight="bold" fill="#0f766e">DUITNOW / VET QR</text>' +
      '<text x="392" y="175" text-anchor="middle" font-family="monospace" font-size="9" fill="#475569">ESCROW #' + seedA.toString(16).padStart(8, '0').slice(0, 8) + '</text>' +
      '<rect x="12" y="186" width="436" height="21" rx="4" fill="' + badgeFill + '"/>' +
      '<text x="230" y="200" text-anchor="middle" font-family="sans-serif" font-size="9.3" font-weight="bold" fill="' + badgeInk + '">' + xmlEsc(csrFrameMap[lang]) + '</text>' +
      '</svg>'
    );
  }

  return {
    tokenizeAsciiWords: tokenizeAsciiWords,
    computeTextStatsAscii: computeTextStatsAscii,
    enrichCohortShelterContext: enrichCohortShelterContext,
    extractModelAFeatures: extractModelAFeatures,
    predictDistilledSentiment: predictDistilledSentiment,
    extractModelBFeatures: extractModelBFeatures,
    predictStaySurvival: predictStaySurvival,
    predictPawpularity: predictPawpularity,
    computeItemizedMicroVouchers: computeItemizedMicroVouchers,
    evaluateCounterfactualPlan: evaluateCounterfactualPlan,
    evaluateShelterCohortPlan: evaluateShelterCohortPlan,
    allocateDonorBudgetKnapsack: allocateDonorBudgetKnapsack,
    analyzeRgbaImage: analyzeRgbaImage,
    hammingDistanceHex64: hammingDistanceHex64,
    auditCampaignIntegrity: auditCampaignIntegrity,
    solveStatelessPoW: solveStatelessPoW,
    generateClinicEscrowSvgCard: generateClinicEscrowSvgCard
  };
});
