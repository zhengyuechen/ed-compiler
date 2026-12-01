Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)


### S = 0  (reference -26.64456000, block2 SU(2) extrapolated)
| code | hardware | D (states or multiplets) | final energy | error | whole run | time to 1e-03 / 3e-04 / 1e-04 / 3e-05 | memory |
|---|---|---|---|---|---|---|---|
| block2 SU(2) | CPU, 64 threads | 300 | -26.64388817 | 6.7e-04 | 131 s | 52 / – / – / – s | 1.5 GiB |
| block2 SU(2) | CPU, 64 threads | 500 | -26.64439955 | 1.6e-04 | 183 s | 64 / 89 / – / – s | 2.5 GiB |
| block2 SU(2) | CPU, 64 threads | 700 | -26.64450412 | 5.6e-05 | 267 s | 74 / 134 / 134 / – s | 3.9 GiB |
| block2 SU(2) | CPU, 8 threads | 700 | -26.64450412 | 5.6e-05 | 308 s | 96 / 169 / 169 / – s | 1.2 GiB |
| block2 SU(2) | CPU, 64 threads | 1000 | -26.64454389 | 1.6e-05 | 444 s | 98 / 230 / 230 / 267 s | 5.2 GiB |
| block2 SU(2) | CPU, 64 threads | 1400 | -26.64455604 | 4.0e-06 | 741 s | 135 / 399 / 399 / 399 s | 8.1 GiB |
| ours (j, k) SU(2) | 1 H100 | 300 | -26.64437778 | 1.8e-04 | 82 s | 45 / 53 / – / – s | 2.0 GiB |
| ours (j, k) SU(2) | 1 H100 | 450 | -26.64450488 | 5.5e-05 | 127 s | 57 / 57 / 71 / – s | 3.9 GiB |
| ours (j, k) SU(2) | 1 H100 | 600 | -26.64453671 | 2.3e-05 | 200 s | 71 / 71 / 95 / 168 s | 6.7 GiB |
| ours v2 (S_z, k) | 1 H100 | 1200 | -26.64444758 | 1.1e-04 | 48 s | 26 / 32 / – / – s | – |
| ours v2 (S_z, k) | 1 H100 | 2400 | -26.64454771 | 1.2e-05 | 109 s | 43 / 43 / 56 / 67 s | – |

best over runs (time to 1e-03 / 3e-04 / 1e-04 / 3e-05):
- block2 SU(2): 52 s (D 300) / 89 s (D 500) / 134 s (D 700) / 267 s (D 1000)
- ours (j, k) SU(2): 45 s (D 300) / 53 s (D 300) / 71 s (D 450) / 168 s (D 600)
- ours v2 (S_z, k): 26 s (D 1200) / 32 s (D 1200) / 56 s (D 2400) / 67 s (D 2400)

### S = 1  (reference -26.50885996, lowest S = 1 energy of any run here)
| code | hardware | D (states or multiplets) | final energy | error | whole run | time to 1e-03 / 3e-04 / 1e-04 / 3e-05 | memory |
|---|---|---|---|---|---|---|---|
| block2 SU(2) | CPU, 64 threads | 300 | -26.50484665 | 4.0e-03 | 281 s | – / – / – / – s | 1.9 GiB |
| block2 SU(2) | CPU, 64 threads | 500 | -26.50689418 | 2.0e-03 | 1025 s | – / – / – / – s | 3.5 GiB |
| block2 SU(2) | CPU, 64 threads | 700 | -26.50810962 | 7.5e-04 | 2671 s | 1885 / – / – / – s | 5.3 GiB |
| block2 SU(2) | CPU, 8 threads | 700 | -26.50810962 | 7.5e-04 | 3080 s | 2160 / – / – / – s | 2.3 GiB |
| block2 SU(2) | CPU, 64 threads | 1000 | -26.50859360 | 2.7e-04 | 3822 s | 1134 / 2913 / – / – s | 7.5 GiB |
| block2 SU(2) | CPU, 64 threads | 1400 | -26.50879418 | 6.6e-05 | 5161 s | 1874 / 2560 / 3871 / – s | 11.3 GiB |
| ours (j, k) SU(2) | 1 H100 | 300 | -26.50669098 | 2.2e-03 | 87 s | – / – / – / – s | 1.6 GiB |
| ours (j, k) SU(2) | 1 H100 | 450 | -26.50798255 | 8.8e-04 | 137 s | 118 / – / – / – s | 3.3 GiB |
| ours (j, k) SU(2) | 1 H100 | 600 | -26.50844262 | 4.2e-04 | 213 s | 130 / – / – / – s | 6.0 GiB |
| ours v2 (S_z, k) | 1 H100 | 1200 | -26.50851862 | 3.4e-04 | 49 s | 32 / – / – / – s | – |
| ours v2 (S_z, k) | 1 H100 | 2400 | -26.50885996 | 0.0e+00 | 113 s | 44 / 59 / 72 / 72 s | – |

best over runs (time to 1e-03 / 3e-04 / 1e-04 / 3e-05):
- block2 SU(2): 1134 s (D 1000) / 2560 s (D 1400) / 3871 s (D 1400) / –
- ours (j, k) SU(2): 118 s (D 450) / – / – / –
- ours v2 (S_z, k): 32 s (D 1200) / 59 s (D 2400) / 72 s (D 2400) / 72 s (D 2400)
