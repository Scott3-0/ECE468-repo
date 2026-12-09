**LiteRT vs Keras** (mixed s=0.5 p=0.1 test noise)

| Model | File size (KB) | Denoised PSNR (dB) | Max abs diff vs Keras | ms / image |
|---|---|---|---|---|
| Keras (.keras) | 5637 | 20.20 | 0.00e+00 | 0.274 |
| LiteRT float32 | 1835 | 20.20 | 2.32e-06 | 1.210 |
| LiteRT dynamic int8 weights | 481 | 20.20 | 5.11e-02 | 7.195 |
