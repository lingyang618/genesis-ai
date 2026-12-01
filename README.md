# Genesis — Birth of an AI

**ランダムな重みから、言葉の兆しが生まれるまで。**

日本語 · [中文](README_ZH.md) · [English](README_EN.md)

PyTorchによる実装・3構成×3シードの対照実験・学習過程をたどる三言語の静的サイト。
約42万パラメータのモデルを通して、実装の正しさと実験の再現性を学びます。


[デモを開く](https://lingyang618.github.io/genesis-ai/) · v0.1.0

![Genesis — local training, measured learning curves and controlled experiments](docs/images/project-preview.jpg)

## WHY — 学習の途中を見たい

言語モデルは、最初から言葉を知っているわけではありません。Genesisは、
小さなモデルが次の一文字を予測する練習を重ね、出力を変えていく過程を
観察するための実験室です。巨大モデルの性能を再現するプロジェクトではなく、
学習の仕組みと実験の限界を、実際の記録とともに公開する教育的なパイロットです。

生成はすべてローカルのPyTorchモデルによるものです。外部LLM APIや、
訓練結果に見せかけた合成データは使っていません。

## WHAT — 三つのモデル、三つのシード

| モデル | パラメータ | 参照できる入力 |
|---|---:|---|
| Bigram | 4,225 | 現在の1文字 |
| 全履歴の因果アテンション | 421,632 | 最大64文字 |
| 局所因果アテンション | 421,632 | 各層8文字、2層で最大15文字 |

Transformerは2層、128次元、4ヘッド、4倍幅のGELU MLP、学習可能な位置埋め込み、
pre-normと残差接続を使用します。Dropoutと学習率スケジュールは使いません。
文字単位の語彙は65文字。語彙が小さく、文字から単語の形が現れる様子を
追いやすい設計です。ただし長い意味的依存関係の学習には非効率です。

静的サイトは日本語が既定で、中文・Englishに切り替えられます。
初期化を含む各実行9段階の損失、固定プロンプトの未編集生成、次文字の予測確率、
レイヤー・ヘッド別のアテンションを探索できます。81段階・162組の観察を保存しました。
緑の球体は原理のイラストであり、計測結果ではありません。

## HOW — 再現して、確かめる

Python 3.13.3 / PyTorch 2.15.0で実行しました。Gitやブラウザ以外のフロントエンド
依存は不要です。既存のPyTorch環境でも実行できます。新規環境を用意する場合：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
source .venv/bin/activate
python -m unittest discover -s tests -v
python -m genesis.train --config configs/smoke-cpu.json --out runs/my-smoke
python3 -m http.server 8765 --bind 127.0.0.1 --directory docs
```

[http://127.0.0.1:8765/](http://127.0.0.1:8765/) を開いてください。既存の公開用JSONで
サイトを見るだけなら、最後のコマンドのみで十分です。`file://`で直接開くとfetchが
制限されます。`docs/`はそのままGitHub Pagesに配置でき、ビルド工程はありません。
コードはMITライセンス。デモはGitHub Pagesで配信します。


### 最小の動作確認と、全実験の再現

上の手順は、依存の導入・テスト・30更新のSmoke Test・既存サイトの表示を
確かめる最小フローです。学習曲線全体の再現は、別途次を実行してください。
公開データを上書きせず、独立した出力先で9実行・81チェックポイントを検証します。

```sh
python -m genesis.experiment --device auto --root runs/reproduction
python -m genesis.export --root runs/reproduction --destination runs/reproduction-export
python -m genesis.verify --root runs/reproduction --site runs/reproduction-export
```

実験コマンドは既存の出力を上書きせず停止します。再実験には新しい`--root`を使い、
exportとverifyにも同じ`--root`を指定してください。`configs/*-seed-*.json`は既定条件です。各実行の実設定は出力先の`config.json`と`result.json`に記録されます。

```sh
python -m genesis.generate runs/final/full-seed-42/step-001200.pt --prompt 'ROMEO:' --tokens 200 --device cpu
python -m genesis.train --config configs/full-seed-42.json --out runs/resumed-full-42 \
  --resume runs/final/full-seed-42/step-000600.pt
```

復元時はデバイスを含め元の設定・コーパス・訓練ソースが一致する必要があります。
チェックポイントは信頼できる自分のファイルだけを使用してください。
ロードには`weights_only=True`を使います。

### 条件と評価

- Tiny Shakespeare 1,115,394文字の先頭90%（1,003,854文字）を訓練、残り111,540文字を検証。
  語彙は訓練部分だけで構築し、窓は分割境界を越えません。検証の未知文字は0。
- シード17・42・123。各実行1,200更新 × batch 16 × context 64 = **1,228,800訓練token**。
  重複を許すランダムサンプリングであり、エポック数や異なる文字数ではありません。
- 全履歴／局所は初期重みとバッチ列を一致。AdamW、LR 0.001、weight decay 0.01、
  gradient clip 1.0。局所窓8は現在位置を含み、最大伝播範囲は`1 + 2 × (8 − 1) = 15`。
- Bigramも同じtoken予算で学習しますが、ゼロ初期化、LR 0.03を使用する別容量の基準です。
- 固定した各128窓 × 64文字 = 8,192目標文字で訓練・検証損失を評価。
  曲線の訓練損失も固定窓での評価であり、その場の訓練バッチの損失ではありません。
- 指標はtoken加重の交差エントロピー（nats/文字）。BPC = loss / ln(2)、perplexity = exp(loss)。
  最終更新を比較し、検証による早期停止・最良チェックポイント選択は行いません。
- 150更新ごと、および初期化時にモデル・optimizer・RNG・設定を保存。
  生成は同じ2プロンプト、温度0.8、サンプリングシード2026/2027、96文字。
  表示する次文字確率は温度1。アテンションと確率は保存重みからCPUで再計算しています。

### 検証と根拠

`genesis.verify`は全81チェックポイントと静的JSONの校正値・損失・生成記録・
162組の予測分布／アテンションを照合し、最終損失をCPUで再計算します。
CPUの途中再開は連続実行とbit単位で一致することを単体テストで確認しました。
MPSは動作確認済みですが、異なるデバイス・ライブラリ間でのbit一致は保証しません。

[生の記録](docs/data/raw/) · [集計とチェックサム](docs/data/manifest.json) ·
[実験設計](docs/experiment.md) · [実行環境](docs/environment.md)

NumPyは不要です。今回の環境ではPyTorchが任意のNumPy連携について警告を出しますが、
本実装は`.numpy()`を使いません。サンドボックスではGPUが見えず、外側の同じPythonで
MPSを確認して訓練しました。CPUへの自動フォールバックにも対応します。

## SO WHAT — 今回わかったことと、まだ言えないこと

最終検証損失（3シードの平均 ± 標本SD、nats/文字）：

| モデル | 最終検証損失 |
|---|---:|
| Bigram | 2.5053 ± 0.0016 |
| 全履歴 | 1.9057 ± 0.0073 |
| 局所 | 1.8714 ± 0.0096 |

局所 − 全履歴の対応差は −0.0199、−0.0340、−0.0488、平均 −0.0343。
「広い文脈なら良くなるか」という仮説に対し、この短い訓練では局所モデルの方が
低い検証損失を示しました。局所的な帰納バイアスや最適化のしやすさが候補ですが、
この実験だけでは原因を分離できません。SDは信頼区間でも有意差検定でもありません。

最終ソースでの9実行の総経過時間は**93.1秒**。初期化・評価・生成・保存を含みます。
修正前のレビュー用実験は118.3秒、30更新のSmoke TestはCPU約0.45秒・MPS約6.25秒。
最終比較には最終ソースの実行だけを使用し、時間から一般的な速度優位を主張しません。

同じプロンプトの出力例（全履歴、seed 42、温度0.8、改変なし）：

```text
Step 0
ROMEO:
OF3QO rGlWG3WF
wUZ':bALSzlHJdQF-Hhf.fl T qLELgYR-3SAoiHMeg'cykgWodUpOTP$k$YOjzStKzwAiwruqy
XPaws

Step 1200
ROMEO:
O, day doth the pless banious pein as the and my freace ence his
deppeit a to the which the eave
```

綴りや語順の兆しはありますが、文法・意味は不安定です。単一著者・3シード・小容量・
短い訓練・部分的な検証窓であり、独立テスト集合はありません。分割位置は重ならなくても、
反復表現が両側に現れる可能性があります。局所実装は密行列へのマスクなので、疎な
アテンションの速度・メモリ効率は検証していません。アテンション重みは推論過程全体の
説明ではなく、サイトで扱う入力は保存済みの2種類のみです。

### 出典・AI支援・公開範囲

コードはMITライセンス。Transformerの標準的な考え方は
[Attention Is All You Need](https://arxiv.org/abs/1706.03762)と
[PyTorchのMPS資料](https://docs.pytorch.org/docs/stable/notes/mps.html)を参照。
モデル・訓練コードは本プロジェクト向けに実装し、既存プロジェクト全体はコピーしていません。
コーパスは[char-rnn](https://github.com/karpathy/char-rnn)のTiny Shakespeare。
上流READMEはMITを宣言していますが、コーパス固有の別ライセンスファイルはありません。
詳細は[data/NOTICE.md](data/NOTICE.md)と[出典・SHA-256](data/provenance.json)を参照。

設計、コード、テスト、ドキュメント、UI、独立したコードレビューにはAIエージェントを
使用しました。人間だけで独立実装・査読した研究とは主張しません。掲載した数値と生成文は
実際の訓練から得たものです。チェックポイント・仮想環境・キャッシュはGit対象外です。
所有者の承認のもと、v0.1.0として公開します。コード・コーパスの出典とAI支援表記を保持します。

[検証記録と未検証範囲](docs/validation.md) · [モバイル表示](docs/images/mobile.jpg)

独立したクリーン環境で、依存導入・最小フロー・全9実験の再現を検証済みです。
[再現結果の実測記録](docs/reproduction.json)：CPU全実験71.0秒、元のMPS群平均との差は最大1.27×10⁻⁶。

[公開環境での確認記録](docs/publication.json) · [公開サイトの画面](docs/images/published.jpg)
