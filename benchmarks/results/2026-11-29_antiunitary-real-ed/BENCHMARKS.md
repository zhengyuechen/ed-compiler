Copy of ed-compiler/results/2026-11-29_antiunitary-real-ed/BENCHMARKS.md (copied 2026-11-30; the original is not maintained here)

# CPU matched-cost measurements

All times below are the recorded floating-point seconds, without rounding.

Cold: one fresh process and empty private compiler cache per case/policy. Warm: median of three fresh processes with that policy's populated cache; each process rebuilds its basis and solves from the same three physical starts. Workflow includes fixture load, model, engine/basis/map/compilation, observable compilation, Lanczos, replay/true residual and total-spin measurement. Imports and the separate seven-product Hv diagnostic are excluded from workflow; the complete parent-process wall time is also reported. No measured search/tuning or transfer is required by these CPU paths.

| Case | Policy | Cold workflow, 1 solve | Warm workflow, 1 solve | Warm workflow, 3 solves | Warm median Hv |
|---|---|---:|---:|---:|---:|
| kagome18 | complex_fly | 2.543142500013346 | 1.3034831769982702 | 3.1771844839895493 | 0.00442093399760779 |
| kagome18 | real_fly | 3.7009440249967156 | 1.0964259619868244 | 2.411181128991302 | 0.003384364004887175 |
| kagome18 | complex_stored | 2.5168536019918974 | 0.4778014210096444 | 0.7162189070077147 | 0.0004404139981488697 |
| kagome18 | complex_layout | 0.9371529209965956 | 0.8523524259944679 | 1.6962884349923115 | 0.0020804939995286986 |
| square20 | complex_fly | 1.9069369299977552 | 0.995679553008813 | 2.177488623005047 | 0.004799371999979485 |
| square20 | real_fly | 2.9252278950007167 | 0.8742673690067022 | 1.8159806890034815 | 0.0037157240003580227 |
| square20 | complex_stored | 2.258559066984162 | 0.4665140499928384 | 0.5875735709923902 | 0.0003046400015591644 |
| square20 | complex_layout | 0.6697108810039936 | 0.533428830000048 | 0.7656860129936831 | 0.0008208770013879985 |
| kagome24 | complex_fly | 24.681188795992057 | 23.93538522500603 | 71.14069057800225 | 0.10682309699768666 |
| kagome24 | real_fly | 20.13489767000283 | 16.958269467999344 | 49.23342341100215 | 0.07653212700097356 |
| kagome24 | complex_stored | 5.520751725991431 | 2.946213547998923 | 7.442278012000315 | 0.007943132004584186 |
| kagome24 | complex_layout | 4.550499956996646 | 4.626628783000342 | 12.08329488200252 | 0.01637640799890505 |

## Complete process wall times and retained array counts

| Case | Policy | Cold full process, 1 solve | Warm full process median, 3 solves | Retained engine arrays + 2 vectors, bytes | Peak process RSS range, bytes |
|---|---|---:|---:|---:|---|
| kagome18 | complex_fly | 2.7060988459998043 | 3.350945414000307 | 340096 | [52813824, 52985856] |
| kagome18 | real_fly | 3.8613130380035727 | 2.5888364049969823 | 260104 | [52658176, 52707328] |
| kagome18 | complex_stored | 2.6458147360026487 | 0.8491675140030566 | 1836168 | [54472704, 54521856] |
| kagome18 | complex_layout | 1.0938175820047036 | 1.8471921109958203 | 1416066 | [53473280, 53522432] |
| square20 | complex_fly | 2.142834510996181 | 2.355692536002607 | 268492 | [52629504, 52748288] |
| square20 | real_fly | 3.0823944689982454 | 1.9790676739939954 | 218035 | [52551680, 52588544] |
| square20 | complex_stored | 2.3925778480042936 | 0.7222541610026383 | 1306946 | [53800960, 53800960] |
| square20 | complex_layout | 0.8124140660002013 | 0.9147832150047179 | 1502672 | [53432320, 53444608] |
| kagome24 | complex_fly | 25.645400641995366 | 72.16762400099833 | 3547032 | [64913408, 64970752] |
| kagome24 | real_fly | 20.86211826699582 | 50.00885040799767 | 2621327 | [58957824, 59650048] |
| kagome24 | complex_stored | 5.732733814998937 | 7.648801709998224 | 25994848 | [87527424, 87560192] |
| kagome24 | complex_layout | 4.8126728540009935 | 12.337540547996468 | 16385651 | [98717696, 98865152] |

The named retained arrays are deduplicated by NumPy allocation. They exclude Python objects, compiled library code/constants, operator closure metadata, fixture arrays and solver replay temporaries. They are not a process peak or GPU capacity measurement. Peak RSS refers to the Python worker, not compiler subprocesses. A supplied start is retained by the existing replay path; replay needs three vectors and its check another. Thus the two-vector column describes the iteration workspace, not the whole benchmark.

## Same-physics checks and ratios

### kagome18

```json
{
  "comparisons": {
    "fly_over_real_cold": 0.6871604873882422,
    "fly_over_real_warm_one": 1.1888474207927722,
    "fly_over_real_warm_three": 1.3176880184520599,
    "fly_over_real_hv": 1.306282063993046,
    "energy_range": 3.375077994860476e-14
  },
  "iterations": [
    99,
    94,
    92
  ],
  "relative_residuals": {
    "complex_fly": 4.927506484924568e-11,
    "real_fly": 4.927500326008304e-11,
    "complex_stored": 4.9274990885351094e-11,
    "complex_layout": 4.927517626786746e-11
  },
  "warm_three_ranges": {
    "complex_fly": [
      3.111473742996168,
      3.196455978009908
    ],
    "real_fly": [
      2.409894352989795,
      2.4758137659882777
    ],
    "complex_stored": [
      0.715998601008323,
      0.899593164001999
    ],
    "complex_layout": [
      1.6789293510082643,
      1.7325246100008371
    ]
  }
}
```

### square20

```json
{
  "comparisons": {
    "fly_over_real_cold": 0.6518934587136802,
    "fly_over_real_warm_one": 1.1388730590963871,
    "fly_over_real_warm_three": 1.1990703624717192,
    "fly_over_real_hv": 1.291638453102827,
    "energy_range": 2.1316282072803006e-14
  },
  "iterations": [
    60,
    57,
    59
  ],
  "relative_residuals": {
    "complex_fly": 2.964302298390948e-11,
    "real_fly": 2.852946753002451e-11,
    "complex_stored": 2.965340032778383e-11,
    "complex_layout": 2.959442551864001e-11
  },
  "warm_three_ranges": {
    "complex_fly": [
      2.1664924420038005,
      2.622076592997473
    ],
    "real_fly": [
      1.7879659960017307,
      1.8524615000060294
    ],
    "complex_stored": [
      0.5874613920022966,
      0.654553168991697
    ],
    "complex_layout": [
      0.7453863539994927,
      0.8276286270047422
    ]
  }
}
```

### kagome24

```json
{
  "comparisons": {
    "fly_over_real_cold": 1.2257916181398,
    "fly_over_real_warm_one": 1.4114285228320418,
    "fly_over_real_warm_three": 1.4449673747876022,
    "fly_over_real_hv": 1.3957941740770876,
    "energy_range": 5.3290705182007514e-14
  },
  "iterations": [
    108,
    106,
    107
  ],
  "relative_residuals": {
    "complex_fly": 4.7290027958395945e-11,
    "real_fly": 4.728992364560115e-11,
    "complex_stored": 4.729002365413344e-11,
    "complex_layout": 4.728994758913845e-11
  },
  "warm_three_ranges": {
    "complex_fly": [
      69.51282831900608,
      73.7311210609987
    ],
    "real_fly": [
      48.98699340200983,
      49.334366522984055
    ],
    "complex_stored": [
      7.208099474999472,
      8.344373234001978
    ],
    "complex_layout": [
      11.683618348011805,
      12.426989625004353
    ]
  }
}
```

These are three-repeat single-core shared-host observations, without a claim of a universal speedup or a confidence interval. Stored and layout engines are part of the comparison. Source hashes, per-solve counts, true residuals, setup costs and all raw measurements are in `benchmarks/`.
