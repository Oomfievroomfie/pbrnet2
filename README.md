pbrnet v2: still entirely vibecoded slop

TRAINED ETHICALLY on public domain data. NOT a generative ai tool. too small to memorize the input's details.

use online: https://oomfievroomfie.github.io/pbrnet2/web/pbr_infer_pair_lr2cos.html

CLI is TBA (need to port the old one with its funky DDS layer)

Successes:
<img width="1920" height="1080" alt="floorp_2026-12-05_15-36-36" src="https://github.com/user-attachments/assets/da61d56d-6160-4865-b094-c779fc231595" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-36-47" src="https://github.com/user-attachments/assets/511cb6ab-896f-4a81-b0d6-8818e2f8f163" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-38-01" src="https://github.com/user-attachments/assets/a8af2799-9fcf-40e8-88cc-e2d4d574d4a3" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-39-07" src="https://github.com/user-attachments/assets/a94e8642-1749-4613-a7fe-3f3111f1d351" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-41-23" src="https://github.com/user-attachments/assets/147e2897-34d4-4733-9b47-0bd52c64f130" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-39-31" src="https://github.com/user-attachments/assets/944d3cf2-9bd8-4806-8d08-daff99bd9864" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-42-38" src="https://github.com/user-attachments/assets/b7c5eab0-2074-4739-9fe5-520adc6df798" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-42-00" src="https://github.com/user-attachments/assets/fd2cb992-5158-4048-a46a-f4833a37ddea" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-44-23" src="https://github.com/user-attachments/assets/3e50d2a2-9676-4e3f-a2f9-06cd23a80178" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-45-39" src="https://github.com/user-attachments/assets/f284669f-68d1-4574-a055-075bc2756591" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-45-32" src="https://github.com/user-attachments/assets/c2a696a2-d16c-46b9-b056-6a1fbac2f0f8" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-47-13" src="https://github.com/user-attachments/assets/b02a1c79-0931-4171-a394-225876504c8d" />

Mixed:
<img width="1920" height="1080" alt="floorp_2026-12-05_15-36-16" src="https://github.com/user-attachments/assets/ad66c2c5-cdf0-47e9-90f8-489e44ccb63a" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-39-18" src="https://github.com/user-attachments/assets/2bb6ae8a-5a3e-4625-8fc6-2707df4e70a3" />
- interpreting the wood as brass is viable but it's splotchy
<img width="1920" height="1080" alt="floorp_2026-12-05_15-40-09" src="https://github.com/user-attachments/assets/8da2728b-37eb-4c45-8477-23fe68eb6e58" />
- handle not recognized as metal
<img width="1920" height="1080" alt="floorp_2026-12-05_15-41-49" src="https://github.com/user-attachments/assets/154695ec-4a8a-4b02-a11c-7f785fcdb665" />
- too much of the background got recognized as metal
<img width="1920" height="1080" alt="floorp_2026-12-05_15-45-03" src="https://github.com/user-attachments/assets/14b2d8f4-02ca-437c-99d4-3f798376180d" />
- gloss on black recognized as metallicity due to nearby actual metal
<img width="1920" height="1080" alt="floorp_2026-12-05_15-46-12" src="https://github.com/user-attachments/assets/c5a6d39f-b66c-41bc-8e4d-2fc49f90181b" />
- roughness mapping is whack

Failures:
<img width="1920" height="1080" alt="floorp_2026-12-05_15-38-14" src="https://github.com/user-attachments/assets/61e9199a-276e-4fe9-99c8-b76e041b216b" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-39-28" src="https://github.com/user-attachments/assets/5ac8af73-699c-49f7-b503-552043d3eea4" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-40-51" src="https://github.com/user-attachments/assets/2aa7740d-c270-48e8-93e1-154b83b8fff4" />
- missed metallicity
<img width="1920" height="1080" alt="floorp_2026-12-05_15-40-58" src="https://github.com/user-attachments/assets/043738a9-fc36-418a-890f-684942e09be6" />
- forcing metallicity turns the cloth part into metal
<img width="1920" height="1080" alt="floorp_2026-12-05_15-43-40" src="https://github.com/user-attachments/assets/b89e6d35-8616-4aec-8b70-5e57685d754a" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-44-05" src="https://github.com/user-attachments/assets/7a1e2be6-9a9c-4350-8711-a466ad1db17f" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-45-16" src="https://github.com/user-attachments/assets/7a9a3491-b25a-4601-8da2-3ed571354294" />
- model's preference for metallifying the chainmail vs leather/cloth is backwards
<img width="1920" height="1080" alt="floorp_2026-12-05_15-46-51" src="https://github.com/user-attachments/assets/4012f01c-a4cb-48fc-ae55-0db1441d267e" />
<img width="1920" height="1080" alt="floorp_2026-12-05_15-46-42" src="https://github.com/user-attachments/assets/438fd2df-8f58-4a0e-8ab2-80bf960f5cc5" />
