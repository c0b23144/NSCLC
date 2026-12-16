# NSCLC
### 使用ファイル
- nsclc.ipynbで実験
  - nsclc2.ipynbに変更(色々書き加えて見づらいため)
- TransAttUnet使用

### 使用データセット
- NSCLC-Radiomics
  - 422患者のCT画像とmask画像
  - trainは各患者から複数のスライスを使用
  - testは最大腫瘍面積1枚のみ

### 学習
学習では以下のファイルを使う
- nsclc2.ipynb
- nsclc_large_train.py
- nsclc_train_fold.py
  - k分割交差検証でつかう
- nsclc_train_by_size3_del.py
  - 特徴別モデルを別々に学習する。
### 評価
- nsclc_size_metrics.py
  - largeとsmallの比較
  - サイズ別bin評価評価
  - 大きい腫瘍と小さい腫瘍の評価のグラフ
- nsclc_size_metrics2.py
  - 5種類のモデルを使用
    - small, large, mix, mix + small, mix + large
  - 折れ線にして表示
  - bin3の詳細棒グラフ
- nsclc_eval_by_size3_3ch
  - 3chに増やしたモデルの評価
  - 折れ線にして表示
- test.py  
  - CT値の範囲の比較、画像表示、オリジナルのCT値表示(一番上)
- nsclc_eval_ct_patient.py
  - CT値で特徴別モデルを作り、3モデルの評価。横軸をサイズから患者IDに変更
- nsclc_low_cases.py
  - eval_ct_patient.pyで低いところと高いところのCT値の分布確認
- nsclc_iou_analysis_3ch_5fold_test_labels.py
  - train, testの特徴量について調べる(5fold用)
- nsclc_fold_sample_iou_confidence.py
  - 同一患者をfold全モデルで推論
  - IoU高中低の割合
  - 確信度のヒートマップ、分布
- plot_sample_iou_fold_comparison.py
  - サンプルのfold別でIoUが変わってないか、pngで分かりやすく
  - csv読み込み
- analyze_train_fold_iou_difference.py
  - IoUの差？
- nsclc_three_model_epoch250_analysis.py
  - 同サンプルで確信度、精度の違いを確かめる

### モデル統合
- nsclc_ensemble_compare_3methods.py
  - いったんやってみた
- nsclc_ensemble_3method_iou_analysis.py
  - これメイン

### SegRes系のファイルについて
3Dデータのセグメンテーション結果(TransAttUnetとの比較)  
今は使ってない

### TransAttUnet
論文のgithubから引用  
↓↓URL貼ってないです
> [TransAttUnet github]()
- TransAttUnet.py
- unet_parts.py
- unet_parts_att_multiscale.py
  - マルチスケールスキップ接続のファイル？
- unet_parts_att_transformer.py
  - アテンション機構のファイル？

ローカルにあるファイル。後でのせる
### overlay.py
CT画像とmaskを重ねて表示する。  
CTとmaskが対応しているかの確認をしている

### dicomNif
CT画像(dcmファイル)をNIfTIに変換

### dcmmaskNif.py
mask画像をそれぞれのindexごとに分けてNifTIにする
