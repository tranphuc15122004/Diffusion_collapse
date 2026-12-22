#!/usr/bin/env node
/**
 * Structural feasibility of PCD on the archived LFstart2 paths.
 * Read-only inputs. No model imports, no new generations. Node 18+, no dependencies.
 * Run in an analysis environment with the archived files, passing colab_runs as argv[2].
 * JSON is printed to stdout. No use of oracle labels for inference.
 */
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
function archive(root) {
  const dir = 'leftruns/lf19/'
  const refs = '20261218_151417/results'
  const rows = []
  for (const seed of [101, 202, 404, 505, 606, 707]) {
    const treatments = dir + (seed < 400 ? 'refine' : seed < 600 ? 'replicate' : 'fresh')
    const baseline = seed < 400 ? refs : dir + 'baselines'
    const det = seed < 400 ? refs : seed < 600 ? 'llada_continued/round2' : dir + 'fresh'
    for (const [arm, folder] of [
      ['LFstart2', treatments],
      ['egi', baseline],
      ['det', det],
      ['tlc10', baseline],
    ]) {
      for (let q = 0; q < 30; q++) {
        const name = seed + '_' + String(q).padStart(2, '0') + '_' + arm + '.json'
        const r = JSON.parse(readFileSync(join(root, folder, 'cells', name), 'utf8'))
        if (r.seed !== seed || r.arm !== arm) throw Error(name)
        rows.push([
          r.id,
          r.seed,
          r.arm,
          r.nfe,
          r.revision,
          r.item_seed,
          r.gold_count,
          r.groups,
          arm === 'LFstart2' ? [r.spec, r.ids, r.order, r.ver] : null,
        ])
      }
    }
  }
  return rows
}

function audit(raw) {
  const assert = (b, m = 'check failed') => {
    if (!b) throw Error(m)
  }
  const sum = (a) => a.reduce((s, v) => s + v, 0),
    mean = (a) => sum(a) / a.length,
    nset = (a) => new Set(a).size,
    seq = (n) => Array.from({ length: n }, (_, i) => i),
    count = (xs, f) => xs.filter(f).length
  const hit = (x) => x !== null,
    hits = (a) => a.filter(hit),
    hist = (a) => [
      ...hits(a)
        .reduce((m, x) => m.set(x, 1 + (m.get(x) || 0)), new Map())
        .values(),
    ]
  const C = (n, k) => {
    if (k > n) return 0
    let z = 1
    for (let i = 1; i <= k; i++) z = (z * (n - i + 1)) / i
    return z
  }
  const U = (a, m) => (m ? sum(a.map((k) => 1 - C(sum(a) - k, m) / C(sum(a), m))) : 0)
  const EH = (a, e) => {
    const m = Math.min(sum(a), sum(e))
    return U(a, m) - U(e, m)
  }
  const STOP = (x) => x === 126081 || x === 126348
  const cells = new Map()
  for (const [id, seed, arm, nfe, rev, tape, gold, g, data] of raw) {
    const key = id + '_' + seed
    if (!cells.has(key)) cells.set(key, { id, seed, tape, gold })
    const c = cells.get(key)
    assert(
      rev === '08b83a6feb34df1a6011b80c3c00c7563e963b07' &&
        nfe === 32 &&
        tape === c.tape &&
        c.gold === gold &&
        gold > 0 &&
        g.length === 8 &&
        !c[arm] &&
        hist(g).length <= gold,
      'metadata ' + key,
    )
    c[arm] = g
    if (arm === 'LFstart2') {
      const [spec, ids, orders, ver] = data
      assert(JSON.stringify(spec) === '{"start":2}' && ids.length === 8 && orders.length === 8)
      c.ver = ver
      c.ev = orders.map((o, i) => {
        const y = ids[i],
          ev = []
        assert(
          y.length === 64 &&
            !y.includes(126336) &&
            o.length === 64 &&
            [...o].sort((a, b) => a - b).every((x, i) => x === 1 + (i >> 1)),
        )
        let B = 64
        for (let t = 0; t < 32; t++) {
          let L = o.findIndex((v) => v > t),
            R = L + 1
          if (R < B && o[R] > t && t >= 4 && t <= 30) {
            if (!c.wide) c.wide = seq(8).map(() => [])
            c.wide[i].push({ t, L, branch: 'W', reason: 'ok', B })
          }
          if (R < B && o[R] === t + 1) {
            const branch = o[L] === t + 1 ? 'C' : 'G'
            const reason = t < 4 ? 'early' : t > (branch === 'C' ? 30 : 29) ? 'late' : 'ok'
            ev.push({ t, L, branch, reason, stop: STOP(y[R]), lstop: STOP(y[L]), B })
          }
          // update only with tokens written at this step
          for (let j = 0; j < B; j++) if (o[j] === t + 1 && STOP(y[j])) B = j
        }
        // independent cross-check via a direct scan over adjacent coordinates
        const direct = []
        for (let R = 1; R < 64; R++) {
          const L = R - 1,
            t = o[R] - 1
          if (o[L] < o[R] || o.slice(0, L).some((v, j) => v > t || STOP(y[j]))) continue
          direct.push([t, L, o[L] === o[R] ? 'C' : 'G'])
        }
        assert(
          JSON.stringify(direct) === JSON.stringify(ev.map((x) => [x.t, x.L, x.branch])),
          'time vs position scan',
        )
        return ev
      })
    }
  }
  const all = [...cells.values()].sort((a, b) => a.id.localeCompare(b.id) || a.seed - b.seed)
  const ids = [...new Set(all.map((x) => x.id))],
    seeds = [101, 202, 404, 505, 606, 707]
  assert(
    ids.length === 30 &&
      all.length === 180 &&
      all.every((c, i) => c.seed === seeds[i % 6] && c.egi && c.det && c.tlc10 && c.LFstart2),
  )
  for (const c of all) {
    c.q = ids.indexOf(c.id)
    c.e = hist(c.egi)
    c.h = hist(c.LFstart2)
    c.d = hist(c.det)
    c.base = EH(c.h, c.e)
    c.a = sum(c.h) - sum(c.d)
    c.r = (100 * (c.h.length - c.d.length)) / c.gold
    c.v = (100 * (c.h.length - hist(c.tlc10).length)) / c.gold
  }
  const events = all.flatMap((c) =>
    c.ev.flatMap((a, i) =>
      a.map((x) => ({ ...x, id: c.id, seed: c.seed, i, g: c.LFstart2[i], m2: sum(c.e) >= 2 })),
    ),
  )
  const ok = (x) => x.reason === 'ok',
    any = (x) => ok(x),
    justC = (x) => ok(x) && x.branch === 'C',
    justG = (x) => ok(x) && x.branch === 'G'
  const stats = (data, filter) => {
    const rows = data.flatMap((c) =>
      c.ev.map((es, i) => ({ c, i, x: es.filter(filter) })).filter((r) => r.x.length),
    )
    const e = rows.flatMap((r) => r.x)
    return {
      events: e.length,
      draws: rows.length,
      questions: nset(rows.map((r) => r.c.id)),
      cells: nset(rows.map((r) => r.c)),
      m2: count(rows, (r) => sum(r.c.e) >= 2),
      m2cells: nset(rows.filter((r) => sum(r.c.e) >= 2).map((r) => r.c)),
      miss: count(rows, (r) => !hit(r.c.LFstart2[r.i])),
      m2miss: count(rows, (r) => !hit(r.c.LFstart2[r.i]) && sum(r.c.e) >= 2),
      repeat: count(
        rows,
        (r) => hit(r.c.LFstart2[r.i]) && count(r.c.LFstart2, (v) => v === r.c.LFstart2[r.i]) > 1,
      ),
      stopR: count(e, (x) => x.stop),
      L0: count(e, (x) => x.L === 0),
      multi: count(rows, (r) => r.x.length > 1),
    }
  }

  // NumPy default_rng(42), PCG64, bounded uint32 (Lemire), bootstrap 5000 by 30
  let state = 274674114334540486603088602300644985544n,
    inc = 332724090758049132448979897138935081983n
  const rand64 = () => {
    state = BigInt.asUintN(128, state * 47026247687942121848144207491837523525n + inc)
    let v = BigInt.asUintN(64, (state >> 64n) ^ state),
      r = state >> 122n
    return BigInt.asUintN(64, (v >> r) | (v << (64n - r)))
  }
  const draws = [],
    N = 5000
  while (draws.length < 30 * N) {
    const v = rand64()
    for (let n of [Number(v & 0xffffffffn), Number(v >> 32n)]) {
      let t = n * 30
      if (t >>> 0 >= 16) draws.push(Math.floor(t / 4294967296))
    }
  }
  assert(draws.slice(0, 5).join(',') === '2,23,19,13,12')
  const B = seq(N).map((_, i) => {
    let b = new Uint8Array(30)
    for (let j = 0; j < 30; j++) b[draws[30 * i + j]]++
    return b
  })
  const bsci = (a, f = 1) => {
    const m = new Float64Array(N)
    for (let i = 0; i < N; i++) {
      let s = 0
      for (let j = 0; j < 30; j++) s += B[i][j] * a[j]
      m[i] = s
    }
    m.sort()
    return [sum(a), 0.025 * m[124] + 0.975 * m[125], 0.975 * m[4874] + 0.025 * m[4875]].map(
      (x) => (x * f) / 30,
    )
  }
  const prompts = (data, fn) => {
    let a = new Array(30).fill(0)
    for (let c of data) a[c.q] += fn(c)
    return a
  }
  const ci = (data, fn, scale = 1) => bsci(prompts(data, fn), (scale * 30) / data.length)
  const pass = (vals) => vals[1] >= -3 - 1e-10
  const metric = (data) => ({
    acc: ci(data, (c) => c.a, 12.5),
    eh: ci(data, (c) => c.base),
    rec: ci(data, (c) => c.r),
    tlc: ci(data, (c) => c.v),
  })

  // For each cell allow arbitrary relabeling on selected draws. Tabulate best paired EH for any hit change.
  function option(c, filter) {
    const mask = c.ev.map((a) => a.some(filter))
    const frozen = hist(c.LFstart2.filter((g, i) => !mask[i])),
      k = count(mask, (x) => x)
    const h = [...frozen, ...new Array(Math.min(8, c.gold) - frozen.length).fill(0)]
    let opts = []
    for (let j = 0; j <= k; j++) {
      if (j) h[h.indexOf(Math.min(...h))]++
      const hr = h.filter((v) => v > 0),
        added = sum(hr) - sum(c.h)
      opts.push({
        added,
        eh: EH(hr, c.e),
        groups: hr.length,
        rec: (100 * (hr.length - c.h.length)) / c.gold,
      })
    }
    const choose = (a) => a.reduce((x, y) => (y.eh >= x.eh - 1e-11 ? y : x))
    const best = choose(opts),
      same = opts.find((o) => o.added === 0),
      full = opts[k]
    assert(best.eh + 1e-9 >= c.base && same.eh + 1e-9 >= c.base && same.rec >= -1e-9)
    const maxGain = best.eh - c.base
    assert(maxGain <= k + 1e-8 && full.added >= 0)
    return { k, best, same, full, maxGain, gainer: maxGain > 1e-9, opts }
  }
  function oracle(data, filter) {
    const m = data.map((c) => Object.assign({ c }, option(c, filter)))
    const floor = ci(data, (c) => c.a, 12.5)
    const keys = ['best', 'same', 'full']
    const out = {
      advCells: count(m, (x) => x.gainer),
      advQ: nset(m.filter((x) => x.gainer).map((x) => x.c.id)),
      maxRescue: sum(m.map((x) => x.full.added)),
      rescueQ: nset(m.filter((x) => x.full.added).map((x) => x.c.id)),
      floor,
    }
    for (let k of keys) {
      const delta = prompts(data, (c) => c.a)
      m.forEach((x) => {
        delta[x.c.q] += x[k].added
      })
      out[k] = {
        eh: mean(m.map((x) => x[k].eh)),
        acc: bsci(delta, (12.5 * 30) / data.length),
        dR: mean(m.map((x) => x.c.v + x[k].rec)),
        dDet: mean(m.map((x) => x.c.r + x[k].rec)),
      }
    }
    return out
  }

  const caps = (filter) => prompts(all, (c) => option(c, filter).full.added)
  const baseA = prompts(all, (c) => c.a)
  const add = (a, b) => a.map((x, i) => x + b[i])
  const sel = (c, i, f) => c.ev[i].some(f)
  const simple = (cond, f = any) => {
    let cap = prompts(all, (c) => count(seq(8), (i) => !hit(c.LFstart2[i]) && sel(c, i, f) && cond(c, i)))
    return [sum(cap), bsci(add(baseA, cap), 12.5 / 6)]
  }
  const gapMap = ids.map((id) => {
    let cs = all.filter((c) => c.id === id)
    return new Set(
      cs.flatMap((c) => [...hits(c.egi), ...hits(c.det), ...hits(c.tlc10), ...hits(c.LFstart2)]),
    )
  })

  const restrict = (c, mode) => {
    if (mode === 'free') return c.gold
    if (mode === 'seen') return gapMap[c.q].size
    if (mode === 'within') return nset(hits([...c.LFstart2, ...c.det, ...c.egi, ...c.tlc10]))
    throw Error(mode)
  }
  const schedule = (f, mode = 'free', data = all) =>
    data.map((c) => {
      const idx = seq(8).filter((i) => sel(c, i, f)),
        ns = idx.map((i) => count(c.ev[i], f))
      const supp = restrict(c, mode)
      const options = seq(1 << idx.length).map((s) => {
        if (supp === 0) return { eh: c.base, rec: 0, added: 0 }
        const a = option(
          {
            ...c,
            gold: supp,
            ev: c.ev.map((es, i) => (idx.includes(i) && s & (1 << idx.indexOf(i)) ? es : [])),
          },
          f,
        )
        assert(a.full.eh >= a.best.eh - 1e-9 || mode !== 'free')
        return {
          eh: a.best.eh,
          added: a.full.added,
          rec: (100 * (a.full.groups - c.h.length)) / c.gold,
          ehAll: a.full.eh,
        }
      })
      return { c, idx, ns, options }
    })
  // Exact conditional expectation of the per-subset oracle; use only for this coupled sample.
  const expectation = (tab, r) => {
    let eh = 0,
      nh = 0,
      rec = 0,
      edits = 0
    for (const { c, idx, ns, options } of tab) {
      const p = ns.map((n) => 1 - (1 - r) ** n)
      edits += sum(p)
      for (let s = 0; s < options.length; s++) {
        let pr = 1
        for (let i = 0; i < idx.length; i++) pr *= s & (1 << i) ? p[i] : 1 - p[i]
        const o = options[s]
        eh += pr * o.eh
        nh += pr * o.added
        rec += pr * o.rec
      }
    }
    return { r, edits, rescues: nh, eh: eh / tab.length, recGain: rec / tab.length }
  }
  const critical = (tab) => {
    let lo = 0,
      hi = 1 - Math.exp(-2)
    if (expectation(tab, hi).eh <= 0) return null
    for (let i = 0; i < 40; i++) {
      let mid = (lo + hi) / 2
      if (expectation(tab, mid).eh > 0) hi = mid
      else lo = mid
    }
    return expectation(tab, hi)
  }
  const free = schedule(any),
    seen = schedule(any, 'seen'),
    within = schedule(any, 'within'),
    old = schedule(justC),
    addedBranch = schedule(justG)
  const capRate = 1 - Math.exp(-2)

  // Fixed bootstrap counts. A3 threshold depends on integer total hit differences.
  // The empirical .025 quantile uses order statistics #125 and #126.
  function lowPass(a) {
    let failures = 0
    for (let i = 0; i < N; i++) {
      const b = B[i]
      let s = 0
      for (let j = 0; j < 30; j++) s += b[j] * a[j]
      if (s <= -44 && ++failures > 125) return false
    }
    return failures < 125 || pass(bsci(a, 12.5 / 6))
  }
  assert(!lowPass(baseA) && lowPass(add(baseA, caps(any))))
  function rng(seed = 42) {
    return () => {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
      let z = seed
      z = Math.imul(z ^ (z >>> 16), 0x7feb352d)
      z = Math.imul(z ^ (z >>> 15), 0x846ca68b)
      return ((z ^ (z >>> 16)) >>> 0) / 4294967296
    }
  }
  function sim(tab, r, trials = 2000, seed = 76021) {
    const rnd = rng(seed),
      rows = tab.map((row) => ({ ...row, ps: row.ns.map((n) => 1 - (1 - r) ** n) }))
    const totals = { r, trials, a3: 0, ehPositive: 0, jointUpper: 0, avgEH: 0 }
    for (let run = 0; run < trials; run++) {
      const a = baseA.slice()
      let gain = 0
      for (let j = 0; j < rows.length; j++) {
        const row = rows[j],
          p = row.ps
        let k = 0
        for (let i = 0; i < p.length; i++) if (rnd() < p[i]) k |= 1 << i
        let val = row.options[k]
        gain += val.eh
        a[row.c.q] += val.added
      }
      const ok = lowPass(a)
      totals.a3 += +ok
      totals.ehPositive += +(gain > 1e-9)
      totals.jointUpper += +(ok && gain > 1e-9)
      totals.avgEH += gain / (rows.length * trials)
    }
    return totals
  }

  function intervention(data, filter = any, distinct = true) {
    // Construct an optimistic feasibility witness, not a policy. Choose the largest accuracy deficits first.
    let ord = data.map((c) => ({
      ...c,
      labels: c.LFstart2.slice(),
      open: c.ev.map((es) => es.some(filter)),
      allowed: [...new Set(hits([...c.LFstart2, ...c.det, ...c.egi, ...c.tlc10]))],
    }))
    const acc = prompts(data, (c) => c.a)
    const moves = []
    let score = () => {
      let rows = ord.map((c) => {
        const h = hist(c.labels)
        return {
          ...c,
          a: sum(h) - sum(c.d),
          base: EH(h, c.e),
          r: (100 * (h.length - c.d.length)) / c.gold,
          v: (100 * (h.length - hist(c.tlc10).length)) / c.gold,
        }
      })
      let m = metric(rows)
      return { edits: moves.length, eh: m.eh[0], acc: m.acc, recDet: m.rec[0], recTLC: m.tlc[0] }
    }
    function apply(rescue) {
      let m
      for (const c of ord) {
        if (!rescue && distinct && moves.some((z) => z[3] === 'diversify' && z[0] === c.id)) continue
        if (rescue && m && acc[c.q] > m.deficit) continue
        for (const i of seq(8)) {
          let v = c.labels[i]
          if (!c.open[i] || hit(v) === rescue || (!rescue && count(c.labels, (g) => g === v) < 2))
            continue
          let h = hist(c.labels),
            eh = EH(h, c.e)
          for (let g of c.allowed) {
            if (g === v || (!rescue && c.labels.includes(g))) continue
            c.labels[i] = g
            let h2 = hist(c.labels),
              gain = EH(h2, c.e) - eh
            c.labels[i] = v
            if (!rescue && gain <= 0) continue
            let deficit = rescue ? acc[c.q] : 0
            if (!m || deficit < m.deficit || (deficit === m.deficit && gain > m.gain + 1e-10))
              m = { c, i, g, gain, deficit }
          }
        }
      }
      if (!m) return false
      let { c, i, g, gain } = m
      c.open[i] = false
      c.labels[i] = g
      acc[c.q] += +rescue
      moves.push([c.id, c.seed, i, rescue ? 'rescue' : 'diversify', gain])
      return true
    }
    while (!pass(bsci(acc, (12.5 * 30) / data.length))) if (!apply(true)) return null
    let afterRescue = score()
    while (score().eh <= 1e-9) if (!apply(false)) return null
    return { afterRescue, final: score(), moves }
  }

  // Existing hit and group labels only. This is an outer bound, not model output.
  function describe(data, f) {
    const o = oracle(data, f),
      s = stats(data, f)
    return {
      ...s,
      ehGainCells: o.advCells,
      ehGainPrompts: o.advQ,
      rescuePrompts: o.rescueQ,
      maxEH: o.best.eh,
      ehSameHits: o.same.eh,
      loBestAcc: o.full.acc[1],
      dAccBest: o.full.acc[0],
    }
  }
  const filters = {
    C: justC,
    G: justG,
    both: any,
    observedStop: (x) => ok(x) && x.stop,
    observedOther: (x) => ok(x) && !x.stop,
    first: (x) => ok(x) && !x.L,
    later: (x) => ok(x) && x.L > 0,
    early: (x) => x.reason === 'early',
    late: (x) => x.reason === 'late',
  }
  const profile = (data) => ({
    base: metric(data),
    C: describe(data, justC),
    G: describe(data, justG),
    both: describe(data, any),
  })
  const summary = Object.fromEntries(
    Object.entries({
      all: seeds,
      dev: [101, 202],
      omit404: [101, 202, 505, 606, 707],
      screen: [404, 505, 606],
      ...Object.fromEntries(seeds.map((s) => [s, [s]])),
    }).map(([k, ss]) => [k, profile(all.filter((c) => ss.includes(c.seed)))]),
  )
  const cases = Object.fromEntries(Object.entries(filters).map(([k, f]) => [k, describe(all, f)]))
  const labels = {
    miss: (c, i) => !hit(c.LFstart2[i]),
    repeat: (c, i) => hit(c.LFstart2[i]) && count(c.LFstart2, (v) => v === c.LFstart2[i]) >= 2,
    onlyNegative: (c, i) => baseA[c.q] < 0,
    missNegative: (c, i) => baseA[c.q] < 0 && !hit(c.LFstart2[i]),
    missEGI2: (c, i) => sum(c.e) >= 2 && !hit(c.LFstart2[i]),
    unseen: (c, i) => !gapMap[c.q].size,
    unaffected: (c, i) => !['covqa_096', 'covqa_048'].includes(c.id),
    detMatch: (c, i) => hit(c.det[i]) && !hit(c.LFstart2[i]),
  }
  const scenarios = Object.fromEntries(
    Object.entries(labels).map(([k, f]) => {
      const data = all.map((c) => ({ ...c, ev: c.ev.map((ev, i) => (f(c, i) ? ev : [])) }))
      return [k, { ...describe(data, any), ehWithin: expectation(schedule(any, 'within', data), 1).eh }]
    }),
  )
  const envelopes = Object.fromEntries(
    Object.entries({ old, addedBranch, free, seen, within }).map(([k, t]) => [
      k,
      {
        threshold: critical(t),
        max: expectation(t, capRate),
        all: expectation(t, 1),
        subsets: sum(t.map((row) => row.options.length)),
      },
    ]),
  )
  const byPrompt = ids.map((id) => {
    const data = all.filter((c) => c.id === id),
      s = stats(data, any),
      stop = stats(data, (x) => ok(x) && x.stop)
    return {
      id,
      gold: data[0].gold,
      lf: sum(data.map((c) => sum(c.h))),
      det: sum(data.map((c) => sum(c.d))),
      diff: sum(data.map((c) => c.a)),
      egi: sum(data.map((c) => sum(c.e))),
      tlc: sum(data.map((c) => hits(c.tlc10).length)),
      seenGroups: gapMap[data[0].q].size,
      eh: mean(data.map((c) => c.base)),
      eligible: s.draws,
      miss: s.miss,
      missStop: stop.miss,
      missOther: stats(data, (x) => ok(x) && !x.stop).miss,
      m2: s.m2,
      m2miss: s.m2miss,
      repeat: s.repeat,
      ehCeiling: mean(data.map((c) => option(c, any).best.eh)),
    }
  })
  const notes = {
    N: all.length,
    versions: [...new Set(all.map((c) => c.ver))].map((ver) => [ver, count(all, (c) => c.ver === ver)]),
    counts: {
      ...Object.fromEntries(
        ['LFstart2', 'det', 'egi', 'tlc10'].map((k) => [
          k,
          [
            sum(all.map((c) => hits(c[k]).length)),
            100 * mean(all.map((c) => hist(c[k]).length / c.gold)),
          ],
        ]),
      ),
    },
    missBoth: stats(all, justC).miss + stats(all, justG).miss - stats(all, any).miss,
    repeatM2: sum(
      all.map((c) => count(seq(8), (i) => sum(c.e) >= 2 && sel(c, i, any) && labels.repeat(c, i))),
    ),
    missRepeatCombo: sum(
      all.map((c) =>
        count(
          seq(8),
          (i) =>
            sum(c.e) >= 2 &&
            sel(c, i, any) &&
            labels.repeat(c, i) &&
            nset(hits([...c.egi, ...c.LFstart2, ...c.det, ...c.tlc10])) > c.h.length,
        ),
      ),
    ),
    timestep: seq(32).map((t) => [
      t,
      ...['C', 'G'].map((b) => count(events, (x) => x.t === t && x.branch === b && ok(x))),
    ]),
    target: intervention(all),
    onlyG: intervention(all, justG),
    removeTwo: intervention(
      all.map((c) => (['covqa_096', 'covqa_048'].includes(c.id) ? { ...c, ev: c.ev.map(() => []) } : c)),
    ),
  }
  const rates = [0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
  function runRates(trials = 5000) {
    return rates.flatMap((r) =>
      [free, within].map((tab, i) => ({
        support: i ? 'within' : 'free',
        ...expectation(tab, r),
        ...sim(tab, r, trials),
      })),
    )
  }

  // A conservative broad support check for wide_simplex (any action may be affected).
  const ww = all.map((c) => ({ ...c, ev: c.wide || seq(8).map(() => []) }))
  const wide = describe(ww, any)
  delete wide.stopR
  const noHist = (x) => x.branch === 'C' && x.t <= 30
  const varChecks = {
    noHistory: describe(all, noHist),
    wide,
    Cseen: expectation(schedule(justC, 'seen'), 1),
    Cwithin: expectation(schedule(justC, 'within'), 1),
    noHistoryConst: expectation(schedule(noHist), 1 - Math.exp(-1)),
    noHistoryLER: expectation(schedule(noHist), 1 - Math.exp(-4)),
  }
  const validate = (x, y) => assert(Math.abs(x - y) < 0.0000051, 'baseline mismatch ' + x + ' vs ' + y)
  const ref = summary.all.base
  for (const [v, xs] of [
    [ref.acc, [-1.38889, -5.97222, 3.19618]],
    [ref.eh, [-0.09576, -0.25095, 0.05656]],
    [ref.rec, [3.84286, 1.94035, 6.25985]],
    [ref.tlc, [1.10547, -0.04247, 2.56086]],
  ]) {
    v.forEach((x, i) => validate(x, xs[i]))
  }
  validate(summary.dev.base.acc[1], -5)
  validate(summary.dev.base.eh[0], 0.02528)
  validate(summary.omit404.base.eh[0], -0.08713)
  validate(summary.omit404.base.acc[1], -6.66667)
  for (const row of free)
    for (const [s, o] of row.options.entries()) {
      assert(o.ehAll === undefined || Math.abs(o.eh - o.ehAll) < 1e-9, 'full hits did not maximize EH')
      if (s > 0) assert(o.eh + 1e-9 >= row.options[s & (s - 1)].eh)
    }
  for (let k = 0; k <= 249; k += 3) {
    let a = baseA.slice(),
      i = k
    for (let j = 0; j < 30; j++) {
      const r = Math.min(i, byPrompt[j].miss)
      a[j] += r
      i -= r
    }
    assert(lowPass(a) === pass(bsci(a, 12.5 / 6)))
  }
  const outputs = { summary, cases, scenarios, envelopes, byPrompt, notes, varChecks }

  return { ...outputs, stress: runRates() }
}

const root = process.argv[2] || fileURLToPath(new URL('../colab_runs/', import.meta.url))
console.log(JSON.stringify(audit(archive(root)), null, 2))
