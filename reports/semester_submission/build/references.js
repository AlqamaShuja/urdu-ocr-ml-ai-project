// Every reference used by the three documents. IEEE style, each with a link.
// Verification: DOIs were resolved through the OpenAlex API and the returned
// title compared with the expected one; arXiv items were checked on their
// abstract pages; the Zenodo record through the Zenodo API (2026-11-29).
module.exports = {
  zia2022:
    "N. u. S. Zia, M. F. Naeem, S. M. K. Raza, M. M. Khan, A. Ul-Hasan, and F. Shafait, “A convolutional recursive deep architecture for unconstrained Urdu handwriting recognition,” __Neural Computing and Applications__, vol. 34, no. 2, pp. 1635–1648, 2022. doi: 10.1007/s00521-021-06498-2. [Online]. Available: https://doi.org/10.1007/s00521-021-06498-2",
  naz2014:
    "S. Naz, K. Hayat, M. I. Razzak, M. W. Anwar, S. A. Madani, and S. U. Khan, “The optical character recognition of Urdu-like cursive scripts,” __Pattern Recognition__, vol. 47, no. 3, pp. 1229–1248, 2014. doi: 10.1016/j.patcog.2013.09.037. [Online]. Available: https://doi.org/10.1016/j.patcog.2013.09.037",
  sabbour2013:
    "N. Sabbour and F. Shafait, “A segmentation-free approach to Arabic and Urdu OCR,” in __Proc. SPIE 8658, Document Recognition and Retrieval XX__, San Francisco, CA, USA, 2013. doi: 10.1117/12.2003731. [Online]. Available: https://doi.org/10.1117/12.2003731",
  graves2006:
    "A. Graves, S. Fernández, F. Gomez, and J. Schmidhuber, “Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks,” in __Proc. 23rd Int. Conf. on Machine Learning (ICML)__, Pittsburgh, PA, USA, 2006, pp. 369–376. doi: 10.1145/1143844.1143891. [Online]. Available: https://doi.org/10.1145/1143844.1143891",
  shi2017:
    "B. Shi, X. Bai, and C. Yao, “An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition,” __IEEE Transactions on Pattern Analysis and Machine Intelligence__, vol. 39, no. 11, pp. 2298–2304, 2017. doi: 10.1109/TPAMI.2016.2646371. [Online]. Available: https://doi.org/10.1109/TPAMI.2016.2646371",
  ulhasan2013:
    "A. Ul-Hasan, S. B. Ahmed, F. Rashid, F. Shafait, and T. M. Breuel, “Offline printed Urdu Nastaleeq script recognition with bidirectional LSTM networks,” in __Proc. 12th Int. Conf. on Document Analysis and Recognition (ICDAR)__, Washington, DC, USA, 2013, pp. 1061–1065. doi: 10.1109/ICDAR.2013.212. [Online]. Available: https://doi.org/10.1109/ICDAR.2013.212",
  naz2017:
    "S. Naz, A. I. Umar, R. Ahmad, I. Siddiqi, S. B. Ahmed, M. I. Razzak, and F. Shafait, “Urdu Nastaliq recognition using convolutional–recursive deep learning,” __Neurocomputing__, vol. 243, pp. 80–87, 2017. doi: 10.1016/j.neucom.2017.02.081. [Online]. Available: https://doi.org/10.1016/j.neucom.2017.02.081",
  jain2017:
    "M. Jain, M. Mathew, and C. V. Jawahar, “Unconstrained OCR for Urdu using deep CNN-RNN hybrid networks,” in __Proc. 4th IAPR Asian Conf. on Pattern Recognition (ACPR)__, Nanjing, China, 2017. doi: 10.1109/ACPR.2017.5. [Online]. Available: https://doi.org/10.1109/ACPR.2017.5",
  rahman2023:
    "A. Rahman, A. Ghosh, and C. Arora, “UTRNet: High-resolution Urdu text recognition in printed documents,” in __Proc. 17th Int. Conf. on Document Analysis and Recognition (ICDAR)__, San José, CA, USA, 2023. doi: 10.1007/978-3-031-41734-4_19. [Online]. Available: https://arxiv.org/abs/2306.15782",
  bai2025:
    "S. Bai et al., “Qwen2.5-VL technical report,” arXiv:2502.13923, 2025. [Online]. Available: https://arxiv.org/abs/2502.13923",
  wang2024:
    "P. Wang et al., “Qwen2-VL: Enhancing vision-language model’s perception of the world at any resolution,” arXiv:2409.12191, 2024. [Online]. Available: https://arxiv.org/abs/2409.12191",
  yang2025:
    "Z. Yang et al., “CC-OCR: A comprehensive and challenging OCR benchmark for evaluating large multimodal models in literacy,” in __Proc. IEEE/CVF Int. Conf. on Computer Vision (ICCV)__, 2025, pp. 21744–21754. [Online]. Available: https://arxiv.org/abs/2412.02210",
  liu2024:
    "Y. Liu et al., “OCRBench: On the hidden mystery of OCR in large multimodal models,” arXiv:2305.07895, 2024. [Online]. Available: https://arxiv.org/abs/2305.07895",
  yaqoob2026:
    "H. Yaqoob, F. Azfar, and E. A. Khan, “Benchmarking vision-language models for Urdu Nastaliq handwriting recognition,” arXiv:2611.01635, 2026. [Online]. Available: https://arxiv.org/abs/2611.01635",
  arif2025:
    "S. Arif and S. Farid, “From press to pixels: Evolving Urdu text recognition,” arXiv:2505.13943, 2025. [Online]. Available: https://arxiv.org/abs/2505.13943",
  hu2022:
    "E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, “LoRA: Low-rank adaptation of large language models,” in __Proc. Int. Conf. on Learning Representations (ICLR)__, 2022. [Online]. Available: https://arxiv.org/abs/2106.09685",
  dettmers2023:
    "T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, “QLoRA: Efficient finetuning of quantized LLMs,” in __Advances in Neural Information Processing Systems 36 (NeurIPS)__, 2023. [Online]. Available: https://arxiv.org/abs/2305.14314",
  houlsby2019:
    "N. Houlsby, A. Giurgiu, S. Jastrzebski, B. Morrone, Q. de Laroussilhe, A. Gesmundo, M. Attariyan, and S. Gelly, “Parameter-efficient transfer learning for NLP,” in __Proc. 36th Int. Conf. on Machine Learning (ICML)__, 2019, pp. 2790–2799. [Online]. Available: https://arxiv.org/abs/1902.00751",
  hochreiter1997:
    "S. Hochreiter and J. Schmidhuber, “Long short-term memory,” __Neural Computation__, vol. 9, no. 8, pp. 1735–1780, 1997. doi: 10.1162/neco.1997.9.8.1735. [Online]. Available: https://doi.org/10.1162/neco.1997.9.8.1735",
  breuel2013:
    "T. M. Breuel, A. Ul-Hasan, M. A. Al-Azawi, and F. Shafait, “High-performance OCR for printed English and Fraktur using LSTM networks,” in __Proc. 12th Int. Conf. on Document Analysis and Recognition (ICDAR)__, Washington, DC, USA, 2013, pp. 683–687. doi: 10.1109/ICDAR.2013.140. [Online]. Available: https://doi.org/10.1109/ICDAR.2013.140",
  baek2019:
    "J. Baek, G. Kim, J. Lee, S. Park, D. Han, S. Yun, S. J. Oh, and H. Lee, “What is wrong with scene text recognition model comparisons? Dataset and model analysis,” in __Proc. IEEE/CVF Int. Conf. on Computer Vision (ICCV)__, 2019, pp. 4715–4723. doi: 10.1109/ICCV.2019.00481. [Online]. Available: https://doi.org/10.1109/ICCV.2019.00481",
  smith2007:
    "R. Smith, “An overview of the Tesseract OCR engine,” in __Proc. 9th Int. Conf. on Document Analysis and Recognition (ICDAR)__, Curitiba, Brazil, 2007, pp. 629–633. doi: 10.1109/ICDAR.2007.4376991. [Online]. Available: https://doi.org/10.1109/ICDAR.2007.4376991",
  ahmed2019:
    "S. B. Ahmed, S. Naz, S. Swati, and M. I. Razzak, “Handwritten Urdu character recognition using one-dimensional BLSTM classifier,” __Neural Computing and Applications__, vol. 31, no. 4, pp. 1143–1151, 2019. doi: 10.1007/s00521-017-3146-x. [Online]. Available: https://doi.org/10.1007/s00521-017-3146-x",
  riaz2022:
    "N. Riaz, H. Arbab, A. Maqsood, K. Nasir, A. Ul-Hasan, and F. Shafait, “Conv-transformer architecture for unconstrained off-line Urdu handwriting recognition,” __International Journal on Document Analysis and Recognition (IJDAR)__, vol. 25, no. 4, pp. 373–384, 2022. doi: 10.1007/s10032-022-00416-5. [Online]. Available: https://doi.org/10.1007/s10032-022-00416-5",
  shaiq2022:
    "M. D. Shaiq, M. D. A. Cheema, and A. Kamal, “Transformer based Urdu handwritten text optical character reader,” arXiv:2206.04575, 2022. [Online]. Available: https://arxiv.org/abs/2206.04575",
  dey2025:
    "S. Dey, A. Alaei, and P. P. Roy, “Handwritten text recognition for low resource languages,” arXiv:2512.01348, 2025. [Online]. Available: https://arxiv.org/abs/2512.01348",
  vaswani2017:
    "A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, “Attention is all you need,” in __Advances in Neural Information Processing Systems 30 (NeurIPS)__, 2017. [Online]. Available: https://arxiv.org/abs/1706.03762",
  dosovitskiy2021:
    "A. Dosovitskiy et al., “An image is worth 16×16 words: Transformers for image recognition at scale,” in __Proc. Int. Conf. on Learning Representations (ICLR)__, 2021. [Online]. Available: https://arxiv.org/abs/2010.11929",
  li2023:
    "M. Li, T. Lv, J. Chen, L. Cui, Y. Lu, D. Florencio, C. Zhang, Z. Li, and F. Wei, “TrOCR: Transformer-based optical character recognition with pre-trained models,” in __Proc. 37th AAAI Conf. on Artificial Intelligence__, 2023, pp. 13094–13102. doi: 10.1609/aaai.v37i11.26538. [Online]. Available: https://doi.org/10.1609/aaai.v37i11.26538",
  kim2022:
    "G. Kim et al., “OCR-free document understanding transformer,” in __Proc. European Conf. on Computer Vision (ECCV)__, 2022. [Online]. Available: https://arxiv.org/abs/2111.15664",
  liu2023llava:
    "H. Liu, C. Li, Q. Wu, and Y. J. Lee, “Visual instruction tuning,” in __Advances in Neural Information Processing Systems 36 (NeurIPS)__, 2023. [Online]. Available: https://arxiv.org/abs/2304.08485",
  chen2024:
    "Z. Chen et al., “InternVL: Scaling up vision foundation models and aligning for generic visual-linguistic tasks,” in __Proc. IEEE/CVF Conf. on Computer Vision and Pattern Recognition (CVPR)__, 2024, pp. 24185–24198. [Online]. Available: https://arxiv.org/abs/2312.14238",
  xiao2024:
    "B. Xiao et al., “Florence-2: Advancing a unified representation for a variety of vision tasks,” in __Proc. IEEE/CVF Conf. on Computer Vision and Pattern Recognition (CVPR)__, 2024. [Online]. Available: https://arxiv.org/abs/2311.06242",
  beyer2024:
    "L. Beyer et al., “PaliGemma: A versatile 3B VLM for transfer,” arXiv:2407.07726, 2024. [Online]. Available: https://arxiv.org/abs/2407.07726",
  marafioti2025:
    "A. Marafioti et al., “SmolVLM: Redefining small and efficient multimodal models,” arXiv:2504.05299, 2025. [Online]. Available: https://arxiv.org/abs/2504.05299",
  poznanski2025:
    "J. Poznanski et al., “olmOCR: Unlocking trillions of tokens in PDFs with vision language models,” arXiv:2502.18443, 2025. [Online]. Available: https://arxiv.org/abs/2502.18443",
  wei2024:
    "H. Wei et al., “General OCR theory: Towards OCR-2.0 via a unified end-to-end model,” arXiv:2409.01704, 2024. [Online]. Available: https://arxiv.org/abs/2409.01704",
  levenshtein1966:
    "V. I. Levenshtein, “Binary codes capable of correcting deletions, insertions, and reversals,” __Soviet Physics Doklady__, vol. 10, no. 8, pp. 707–710, 1966.",
  neudecker2021:
    "C. Neudecker, K. Baierer, M. Gerber, C. Clausner, A. Antonacopoulos, and S. Pletschacher, “A survey of OCR evaluation tools and metrics,” in __Proc. 6th Int. Workshop on Historical Document Imaging and Processing (HIP)__, Lausanne, Switzerland, 2021, pp. 13–18. doi: 10.1145/3476887.3476888. [Online]. Available: https://doi.org/10.1145/3476887.3476888",
  zenodo2021:
    "A. Ul-Hasan and F. Shafait, “NUST-UHWR: An unconstrained offline Urdu handwriting recognition dataset with line images and ground truth transcriptions (version 1.0),” Zenodo, 2021. doi: 10.5281/zenodo.21674269. [Online]. Available: https://zenodo.org/records/21674269",
  unicode_uax15:
    "The Unicode Consortium, “Unicode Standard Annex #15: Unicode normalization forms,” Unicode, Inc. [Online]. Available: https://www.unicode.org/reports/tr15/",
  utrnet_repo:
    "A. Rahman, “UTRNet: High-resolution Urdu text recognition – code and datasets (UTRSet-Real, UTRSet-Synth, UrduDoc),” GitHub repository, 2023. [Online]. Available: https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition",
  pytorch2019:
    "A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in __Advances in Neural Information Processing Systems 32 (NeurIPS)__, 2019. [Online]. Available: https://arxiv.org/abs/1912.01703",
  wu2018groupnorm:
    "Y. Wu and K. He, “Group normalization,” in __Proc. European Conf. on Computer Vision (ECCV)__, 2018. [Online]. Available: https://arxiv.org/abs/1803.08494",
  loshchilov2019:
    "I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in __Proc. Int. Conf. on Learning Representations (ICLR)__, 2019. [Online]. Available: https://arxiv.org/abs/1711.05101",
};
