# 新闻文本分析与人民币汇率预测

## 文件结构

| 文件 | 功能 |
|---|---|
| 01_filter_china_news.py | 正文关键词初筛、五级评分精筛及标题筛选 |
| 02_split_information.py | 通义千问逐句分离预期信息和历史信息 |
| 03_preprocess_tokens.py | 候选短语发现、人工审核、短语固化及词形还原、停用词处理 |
| 04_describe_corpora.py | 语料描述性统计与词频 |
| 05_train_topics.py | LDA/sLDA 主题建模、主题质量评价及日度主题关注度 |
| 06_forecast_evaluate.py | 五年滚动预测、基准模型、样本外评价及主题贡献 |
| 07_run_and_collect.py | 批量运行与结果汇总 |
| _common.py / _text_rules.py | 公共函数、关键词词典与文本处理规则 |
| _phrase_rules.py | 短语发现、规则生成与 Aho-Corasick 多模式匹配 |

## 环境

    python -m pip install -r requirements.txt
    python -m spacy download en_core_web_lg
    python -m nltk.downloader wordnet omw-1.4

输入目录为 data/，输出目录为 outputs/。

- data/final_merged_all_news.csv：date、title、content。
- china_keywords_collection.json：正文筛选关键词词典，每个对象包含 keyword、aliases、relevance_tier（1–5）。
- data/USDCNY_daily.csv：date、close。人民币升值定义为正；使用 CNYUSD 报价时设置 --quote cnyusd。
- data/controls_daily.csv：date、cpi_diff、ip_diff、m2_diff、rate3m_diff。扩展控制变量为 rate10y_diff、epu、sp500、vix、wti、gold。date 为数据可用日期。
- 自定义短语词典与停用词表通过 --phrase-dict 和 --stopwords 指定。

## 1. 语料构建

正文筛选采用 FlashText 快速匹配候选新闻，再使用 spaCy PhraseMatcher 计算关键词频率分、前10句奖励、假设句及否定句扣分。相关性积分达到 5 分的新闻进入最终语料。

    python 01_filter_china_news.py --mode content --keyword-json china_keywords_collection.json

候选语料、最终语料和被拒绝文章分别保存为 data/china_news_candidates.csv、data/china_news.csv 和 data/china_news_rejected_articles.csv。

标题筛选使用附录关键词词典：

    python 01_filter_china_news.py --mode title


配置 QWEN_CHAT_COMPLETIONS_URL 和 DASHSCOPE_API_KEY 环境变量，运行句级分类：

    python 02_split_information.py --mode llm --allow-external-api

模型默认 qwen-turbo-2025-04-28。混合语句的归类通过 --mixed-policy 设置。也可导出句子或导入已有分类标签：

    python 02_split_information.py --mode export-sentences
    python 02_split_information.py --mode import-labels --labels data/sentence_labels_reviewed.csv

### 短语发现与固化

对中国相关新闻正文进行预分词，使用 Gensim Phrases（min_count=20、threshold=10）和 spaCy NER 发现统计短语及多词命名实体。候选池按实际频率过滤（至少 10 次），重叠来源优先保留 NER 结果，按频率选取最多 5,000 条进行人工审核。

    python 03_preprocess_tokens.py --mode discover

在 data/candidate_phrases_for_review.csv 中填写 action_code（1 为合并，2 为将短语各词加入停用词表，其他为跳过）和 standard_form（如 people's bank of china 对应 people's_bank_of_china）。保存为 data/candidate_phrases_for_review_reviewed.csv。专家规则可存入 data/expert_rules.csv，列名为 phrase_to_merge、standard_form。

    python 03_preprocess_tokens.py --mode build-rules

生成 merge_dict.pkl、new_stopwords.pkl，以及对应的 JSON、TXT 和审核用 CSV。清洗阶段自动读取 data/merge_dict.json 和 data/new_stopwords.txt；项目停用词表为 data/project_specific_stopwords.txt。Aho-Corasick 自动机按完整词边界匹配，重叠短语优先固化较长者。

文本预处理及描述统计：

    python 03_preprocess_tokens.py
    python 04_describe_corpora.py

也可直接指定短语与停用词词典：

    python 03_preprocess_tokens.py --phrase-dict data/merge_dict.pkl --reviewed-stopwords data/new_stopwords.pkl --trusted-pickle

完整 WSJ 语料统计可在预处理阶段使用 --all-wsj data/final_merged_all_news.csv，短语与停用词表可同步传入。预处理生成全部信息、预期信息、历史信息三类分词语料。

## 2. 主题建模

sLDA 以未来三个交易日人民币涨跌方向为二元监督信号。在全文、预期和历史语料中分别设定 6、6、4 个主题，计算文章级主题概率并按交易日等权平均。

    python 07_run_and_collect.py --mode topics

主题一致性与拟合优度比较：

    python 07_run_and_collect.py --mode topics --grid

全期描述性主题分析可使用 05_train_topics.py 的 --retrospective 参数。样本外预测使用预测开始前训练的主题模型。

## 3. 样本外预测及稳健性分析

采用五年固定滚动窗口，预测期为 2018-01-02 至 2025-02-28。基准模型使用中美宏观经济变量之差，预测模型进一步加入主题关注度变化。论文主规格为未来一交易日收益率，稳健性分析包含 2、5、10、20 个交易日及扩展控制变量。

根据主题高频词确定参考主题编号，并在 data/reference_topics.json 中设置各模型的映射。键为 lda_all、lda_expect、lda_history、slda_all、slda_expect、slda_history，值为相应的 topic_N 列名。全文、预期、历史语料的参考主题分别为债券、生活、劳动力；按模型实际关键词匹配。

主模型及主题贡献：

    python 07_run_and_collect.py --reference-topics data/reference_topics.json --ablation

多期限及扩展控制变量：

    python 07_run_and_collect.py --reference-topics data/reference_topics.json --horizons 1 2 5 10 20 --control-sets base4 extended10

评价指标包括样本外 R²、相对 RMSE、单侧 DM 检验及累积平方预测误差。主题贡献按删除单一主题后样本外 R² 的变化计算。

## 4. 汇总

    python 07_run_and_collect.py --mode collect

主题质量、关键词、样本外预测及主题贡献结果按实验目录保存，汇总文件为 outputs/research_results.xlsx。各脚本可使用 --help 查看参数。
