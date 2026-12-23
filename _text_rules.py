"""共享标题筛选词典、词形还原和文本清洗规则。
"""
from __future__ import annotations
import re
import unicodedata
import spacy
from nltk.corpus import wordnet

CHINA_KEYWORDS = {'地理名称': ['China', 'Chinese', 'Beijing', 'Hong Kong', 'Shanghai', 'Chongqing', 'Guangzhou', 'Hangzhou', 'Macau', 'Shenzhen', 'Tianjin', 'Wuhan', 'Chengdu', 'Nanjing', 'Suzhou', 'Guangdong', 'Anhui', 'Fujian', 'Gansu', 'Guizhou', 'Hainan', 'Hebei', 'Heilongjiang', 'Henan', 'Hubei', 'Hunan', 'Jiangsu', 'Jiangxi', 'Jilin', 'Liaoning', 'Qinghai', 'Shaanxi', 'Shandong', 'Shanxi', 'Sichuan', 'Yunnan', 'Zhejiang', 'Taiwan', 'Tibet', 'Xinjiang', 'Guangxi Zhuang Autonomous Region', 'Inner Mongolia Autonomous Region', 'Ningxia Hui Autonomous Region', 'Tiananmen Square', 'Three Gorges Dam', 'Forbidden City', 'Great Wall', 'Yangtze River', 'Yellow River'], '政治机构和人物': ['Chinese Communist Party', "Chinese People's Political Consultative Conference", "National People's Congress", 'State Council', 'Cyberspace Administration of China', 'Ministry of Commerce', 'Ministry of Finance', 'Ministry of Foreign Affairs', 'Ministry of Industry and Information Technology', 'National Development and Reform Commission', 'State-owned Assets Supervision and Administration Commission', 'Xi Jinping', 'Mao Zedong', 'Li Qiang', 'Wang Huning', 'Zhao Leji', 'Cai Qi', 'Ding Xuexiang', 'Han Zheng', 'Hu Jintao', 'Jiang Zemin', 'Li Keqiang', 'Wen Jiabao', 'Zhu Rongji', 'Deng Xiaoping', 'Zhou Enlai', 'Li Peng'], '经济和金融': ['Chinese economy', 'SOE', 'property crisis', 'CITIC Group', 'A-shares', 'Agricultural Bank of China', 'Bank of China', 'China Construction Bank', 'China Securities Regulatory Commission', 'Industrial & Commercial Bank of China', 'LGFV', "People's Bank of China", 'Renminbi', 'State Administration of Foreign Exchange', 'local government debt', 'ADRs', 'Asian Infrastructure Investment Bank', 'Bank of Communications', 'CICC', 'China Life', 'China Merchants Bank', 'H-shares', 'Huarong', 'Liu He', 'Pan Gongsheng', 'Ping An', 'Wu Qing', 'Yi Gang', 'Yi Huiman', 'Zhongzhi', 'Zhou Xiaochuan', 'shadow banking', 'HSBC Holdings'], '企业和行业': ['Alibaba', 'Tencent', 'Baidu', 'Huawei', 'ByteDance', 'JD.com', 'Meituan', 'Pinduoduo', 'Xiaomi', 'BYD', 'CATL', 'FAW Group', 'Geely', 'Li Auto', 'NIO', 'SAIC Motor', 'XPeng', 'CNOOC', 'PetroChina', 'Sinopec', 'Foxconn', 'Gree', 'Haier', 'Midea', 'COSCO', 'SF Express', 'Colin Huang', 'Hui Ka Yan', 'Jack Ma', 'Lei Jun', 'Meng Wanzhou', 'Pony Ma', 'Ren Zhengfei', 'Robin Li', 'Wang Chuanfu', 'Zhang Yiming', 'Zhong Shanshan;\nSemiconductor (HiSilicon', 'SMIC', 'Taiwan Semiconductor Manufacturing)', 'Satellite Technology (BeiDou', 'Gaofen', 'Yaogan)', 'Aerospace (China National Space Administration', 'Long March', 'Tiangong space station', 'Jiuquan', 'Shenzhou', 'Tianwen', 'Wenchang', 'Yutu', 'Zhurong)', 'Telecommunications (China Mobile', 'China Telecom', 'China Unicom)', 'Fintech (Alipay', 'Ant Group)'], '文化': ['Confucius', 'Confucius Institute', 'Panda', 'Ang Lee', 'Confucianism', 'Jackie Chan', 'Lang Lang', 'Spring Festival', 'Yin Yang', 'Zhang Yimou', 'Fuxi', 'Guan Yu', 'Hou Yi', 'Jade Emperor', 'Nezha', 'Nuwa', 'Pangu', 'Shennong', 'Sun Wukong', 'Tang Sanzang', 'Yellow Emperor', 'Zhu Bajie', 'gaokao', 'involution', 'lying flat', "People's Daily", 'Xinhua', 'China Daily', 'miHoYo'], '外交和军事': ['Wang Yi', 'Hua Chunying', 'Qin Gang', 'Wolf Warrior diplomacy', 'Xie Feng', 'Yang Jiechi', 'Zhao Lijian', 'Cui Tiankai', 'Cross-strait relations', 'One-China policy', 'Taiwan Strait', 'US-China relations', 'US-China trade war', 'BRICS', 'Shanghai Cooperation Organization', 'South China Sea', "People's Liberation Army", 'DF-21D', 'DF-41', 'Dongfeng', 'Fujian', 'J-20', 'Type 055', 'hypersonic missile', 'Liaoning', 'Shandong'], '政策': ['Reform and Opening Up', 'Belt and Road Initiative', 'Five-Year Plan', 'One country two systems', 'common prosperity', 'dual circulation', 'dynamic zero-COVID', 'one-child policy', 'hukou']}


PROTECTED_UPPER_TOKENS = set(['USD', 'CNY', 'RMB', 'CNH', 'HKD', 'JPY', 'EUR', 'GBP', 'AUD', 'CAD', 'CHF', 'SGD', 'KRW', 'TWD', 'USD/CNY', 'USDCNY', 'USD/CNH', 'USDCNH', 'USD/HKD', 'USDJPY', 'EURUSD', 'GBPUSD', 'CPI', 'PPI', 'PMI', 'NBS', 'CFLP', 'GDP', 'GNI', 'CPIH', 'PCE', 'COREPCE', 'ICS', 'ISM', 'WTI', 'BRENT', 'ICE', 'NYMEX', 'LME', 'LBMA', 'M2', 'M1', 'FX', 'FXI', 'FXCNH', 'SAFE', 'QE', 'QT', 'MLF', 'RRR', 'LPR', 'OMO', 'SLO', 'SLF', 'SOFR', 'LIBOR', 'EURIBOR', 'SHIBOR', 'HIBOR', 'IPO', 'SPO', 'SEO', 'FPO', 'DPO', 'ADR', 'GDR', 'ETF', 'ETN', 'REIT', 'CEF', 'MBS', 'ABS', 'CDO', 'CDS', 'CLO', 'SPX', 'SP500', 'S&P', 'DJI', 'DJIA', 'INDU', 'IXIC', 'NASDAQ', 'NYSE', 'HSI', 'HSCEI', 'CSI300', 'SSE', 'SZSE', 'STAR', 'TOPIX', 'NKY', 'DAX', 'CAC40', 'FTSE', 'FTSE100', 'STOXX', 'STOXX600', 'MSCI', 'ACWI', 'EM', 'EEM', 'KWEB', 'UST', 'TIPS', 'BTP', 'OAT', 'GILT', 'PBOC', 'NDRC', 'MOF', 'SASAC', 'CBIRC', 'CSRC', 'SAMR', 'MIIT', 'MOFCOM', 'MEE', 'CAC', 'FOMC', 'FED', 'FRB', 'FDIC', 'OCC', 'SEC', 'CFTC', 'CFPB', 'BIS', 'IMF', 'WB', 'WTO', 'OECD', 'ADB', 'AIIB', 'EBRD', 'ECB', 'BOE', 'BOJ', 'SNB', 'MAS', 'HKMA', 'CBC', 'BOK'])
PROTECTED_PROPER_NOUNS = set(['united_states', 'united_kingdom', 'european_union', 'euro_area', 'hong_kong', 'macau', "people's_republic_of_china", "people's_bank_of_china", 'ministry_of_finance', 'national_development_and_reform_commission', 'state_administration_of_foreign_exchange', 'state_council', 'federal_reserve', 'federal_reserve_bank', 'federal_open_market_committee', 'department_of_treasury', 'us_treasury', 'white_house', 'commerce_department', 'treasury_department', 'labor_department', 'energy_department', 'justice_department', 'house_of_representatives', 'senate', 'congress', 'hong_kong_monetary_authority', 'monetary_authority_of_singapore', 'bank_of_japan', 'bank_of_england', 'european_central_bank', 'world_trade_organization', 'international_monetary_fund', 'world_bank', 'bank_for_international_settlements', 'dow_jones', 'dow_jones_industrial_average', 's&p_500', 'nasdaq_composite', 'hang_seng_index', 'csi_300', 'shanghai_composite', 'shenzhen_component', 'star_market'])
PLURALIA_TANTUM = set(['news', 'earnings', 'treasuries', 'securities', 'futures', 'derivatives', 'munis', 'proceeds', 'savings', 'logistics', 'economics', 'politics', 'minutes', 'species', 'series', 'commons', 'goods', 'equities', 'odds', 'headquarters', 'whereabouts', 'data', 'media'])
IRREGULAR_NOUNS = {'indices': 'index', 'analyses': 'analysis', 'crises': 'crisis', 'theses': 'thesis', 'phenomena': 'phenomenon', 'curricula': 'curriculum', 'stimuli': 'stimulus', 'alumni': 'alumnus', 'bacteria': 'bacterium', 'strata': 'stratum', 'children': 'child', 'people': 'person', 'men': 'man', 'women': 'woman', 'feet': 'foot', 'teeth': 'tooth', 'mice': 'mouse', 'geese': 'goose', 'appendices': 'appendix', 'matrices': 'matrix', 'vertices': 'vertex', 'media': 'media', 'data': 'data'}
MUST_SINGULARIZE = set(['highs', 'lows', 'averages', 'totals', 'medians', 'means', 'rates', 'hikes', 'cuts', 'increases', 'decreases', 'tightenings', 'easings', 'auctions', 'yields', 'spreads', 'premiums', 'discounts', 'valuations', 'prices', 'quotes', 'trades', 'orders', 'volumes', 'turnovers', 'listings', 'delistings', 'buybacks', 'buyouts', 'placements', 'offerings', 'allocations', 'settlements', 'inflows', 'outflows', 'funds', 'holdings', 'assets', 'liabilities', 'mortgages', 'loans', 'deposits', 'withdrawals', 'repayments', 'defaults', 'foreclosures', 'delinquencies', 'write-offs', 'impairments', 'provisions', 'coupons', 'maturities', 'tranches', 'covenants', 'dividends', 'exports', 'imports', 'tariffs', 'quotas', 'sanctions', 'inventories', 'shipments', 'backlogs', 'capacities', 'outages', 'deliveries', 'costs', 'fees', 'wages', 'salaries', 'revenues', 'expenses', 'profits', 'losses', 'margins', 'receivables', 'payables', 'write-downs', 'cashflows', 'cash-flows', 'jobs', 'claims', 'vacancies', 'layoffs', 'hirings', 'investors', 'traders', 'buyers', 'sellers', 'lenders', 'borrowers', 'officials', 'regulators', 'manufacturers', 'retailers', 'airlines', 'refiners', 'producers', 'consumers', 'measures', 'policies', 'programs', 'guidelines', 'frameworks', 'approvals', 'rejections', 'delays', 'closures', 'reopenings'])
COMPOUND_EXCEPTIONS_HEAD_LEFT = set(['attorneys-general', 'courts-martial', 'mothers-in-law', 'passers-by', 'lookers-on'])
PLACEHOLDER_TOKENS = set(['na', 'n.a.', 'n/a', 'none', 'null', 'unknown', 'unk', '-', '—', '--', 'n.a', 'n/a'])
DEMONYM_MAP = {'japanese': 'japan', 'chinese': 'china', 'american': 'united_states', 'us': 'united_states', 'u.s.': 'united_states', 'usa': 'united_states', 'u.s.a.': 'united_states', 'british': 'united_kingdom', 'uk': 'united_kingdom', 'u.k.': 'united_kingdom', 'britain': 'united_kingdom', 'korean': 'korea', 'russian': 'russia', 'hongkonger': 'hong_kong', 'hongkong': 'hong_kong'}
ABBREV_WHITELIST = set(['gdp', 'cpi', 'ppi', 'pmi', 'fdi', 'fomc', 'ecb', 'imf', 'wto', 'oecd', 'opec', 'pboc', 'fed', 'sec', 'usd', 'cny', 'rmb', 'eur', 'jpy', 'hkd', 'gbp', 'etf', 'libor', 'sofr', 's&p', 'sp500', 'ipo', 'mbs', 'abs', 'npl', 'cds', 'ai', 'ev', '5g', 'fy', 'q1', 'q2', 'q3', 'q4', 'fy24', 'fy25'])
LEMMA_EXCEPTIONS = {'options': 'option', 'services': 'service', 'building': 'building', 'increasing': 'increase', 'ishar': 'ishares', 'dow_jon': 'dow_jones', 'intl': 'international', 'inst': 'institutional', 'inv': 'investment', 'chang': 'change', 'amer': 'america', 'rowe': 't_rowe_price', 'stor': 'store', 'engy': 'energy', 'pric': 'price', 'shar': 'share', 'sal': 'sale', 'gam': 'game', 'movy': 'movie', 'executif': 'executive', 'rat': 'rate', 'airlin': 'airline', 'phon': 'phone', 'profund': 'profunds', 'issu': 'issue', 'employe': 'employee', 'mil': 'million', 'newswir': 'newswire', 'new_orlean': 'new_orleans'}
import unicodedata
_APOSTROPHE = ("'", '’', 'ˈ')
_UC_TOKEN = re.compile('^[A-Z]{2,6}$')
_NO_VOWEL = re.compile('^[A-Za-z]{2,4}$')

def _norm(s: str) -> str:
    return unicodedata.normalize('NFKC', s)

def _is_protected_token(text: str) -> bool:
    t = _norm(text)
    return t in PROTECTED_PROPER_NOUNS or _UC_TOKEN.match(t) is not None or t in PROTECTED_UPPER_TOKENS

def _strip_possessive(text: str) -> str:
    t = _norm(text)
    for ap in _APOSTROPHE:
        if t.endswith('s' + ap):
            return t[:-1 - len(ap)]
        if t.endswith(ap):
            return t[:-len(ap)]
    return t

def _split_compound(text: str):
    t = _norm(text)
    if '_' in t:
        return (t.split('_'), '_')
    if '-' in t:
        return (t.split('-'), '-')
    return ([t], None)

def _join_compound(parts, sep):
    return parts[0] if not sep else sep.join(parts)

def _singularize_regular_noun(form: str) -> str:
    w, wl = (form, form.lower())
    if wl.endswith('ies') and len(wl) > 3:
        return w[:-3] + 'y'
    if wl.endswith('ves') and len(wl) > 3:
        return w[:-3] + 'f'
    if wl.endswith('oes') and len(wl) > 3:
        return w[:-2]
    if any((wl.endswith(s) for s in ('xes', 'zes', 'ches', 'shes'))) and len(wl) > 4:
        return w[:-2]
    if any((wl.endswith(s) for s in ('sses', 'zzes'))) and len(wl) > 4:
        return w[:-2]
    if wl.endswith('es') and len(wl) > 3:
        return w[:-2]
    if wl.endswith('s') and (not wl.endswith('ss')) and (len(wl) > 2) and (not wl.endswith('us')) and (not wl.endswith('is')):
        return w[:-1]
    return w

def singularize_noun_surface_only(token_text: str, force: bool=False) -> str:
    """
    名词单数化：处理复合词、所有格、不规则名词及复数保护词。
    """
    w0 = token_text
    w = _strip_possessive(w0)
    parts, sep = _split_compound(w)
    compound_key = '-'.join(parts) if sep == '-' else '_'.join(parts)
    if compound_key in COMPOUND_EXCEPTIONS_HEAD_LEFT and len(parts) >= 2:
        head = parts[0]
        low = head.lower()
        parts[0] = IRREGULAR_NOUNS.get(low, _singularize_regular_noun(head))
        return _join_compound(parts, sep)
    head = parts[-1]
    low = head.lower()
    if low in PLURALIA_TANTUM:
        return _join_compound(parts, sep)
    if low in IRREGULAR_NOUNS:
        parts[-1] = IRREGULAR_NOUNS[low]
        return _join_compound(parts, sep)
    if force or low in MUST_SINGULARIZE:
        parts[-1] = _singularize_regular_noun(head)
        return _join_compound(parts, sep)
    parts[-1] = _singularize_regular_noun(head)
    return _join_compound(parts, sep)

def map_demonym_minimal(word_lower: str) -> str:
    """国家及国籍词映射。"""
    return DEMONYM_MAP.get(word_lower, word_lower)

def is_noise_abbrev(token_text: str) -> bool:
    """
    噪声缩写清理规则：
      - 全大写 1–3：删除（白名单/保护除外）
      - 无元音 2–4：删除（如 QRS, BRX）
      - 同字符重复：删除（AAA, BBBB）
      - 含数字的短串（2–4）：删除（Q3, H1, FY24）——若需保留放白名单
    """
    t = token_text or ''
    raw = t.strip()
    if not raw:
        return False
    low = raw.lower()
    if low in ABBREV_WHITELIST:
        return False
    if _is_protected_token(raw):
        return False
    if re.fullmatch('[A-Z]{1,3}', raw):
        return True
    if re.fullmatch('([A-Za-z])\\1{1,}', raw):
        return True
    if re.fullmatch('[A-Za-z0-9]{2,4}', raw) and re.search('\\d', raw):
        return True
    if _NO_VOWEL.match(raw) and (not re.search('[AEIOUaeiou]', raw)):
        return True
    return False

def convert_adv_to_adj_wordnet(adverb: str) -> str | None:
    """使用 WordNet 将副词转换为形容词。"""
    for syn in wordnet.synsets(adverb, pos=wordnet.ADV):
        for lemma in syn.lemmas():
            for related_form in lemma.derivationally_related_forms():
                if related_form.synset().pos() == 'a':
                    return related_form.name().replace('_', '_')
    return None

def convert_adv_to_adj_spacy(token: spacy.tokens.Token, nlp) -> str | None:
    """根据 -ly 后缀及词汇表转换副词。"""
    text_lower = token.text.lower()
    if not text_lower.endswith('ly'):
        return None
    potential_adj = text_lower[:-2]
    if potential_adj.endswith('i'):
        potential_adj = potential_adj[:-1] + 'y'
    if not potential_adj or not potential_adj.isalpha():
        return None
    if nlp.vocab[potential_adj].has_vector or potential_adj in nlp.vocab:
        if token.lemma_ == 'early' and potential_adj == 'ear':
            return None
        return potential_adj
    return None

def ultimate_lemmatizer(token: spacy.tokens.Token, nlp) -> str:
    """
    按词性进行词形还原、名词单数化及国家和国籍词映射。
    """
    token_lower = token.text.lower()
    if token_lower in LEMMA_EXCEPTIONS:
        return LEMMA_EXCEPTIONS[token_lower]
    final_lemma = token.lemma_.lower()
    if token.pos_ == 'ADV':
        wn_adj = convert_adv_to_adj_wordnet(token.text)
        if wn_adj:
            return wn_adj
        spacy_adj = convert_adv_to_adj_spacy(token, nlp)
        if spacy_adj:
            return spacy_adj
        return final_lemma
    if token.pos_ in ('NOUN', 'PROPN'):
        raw = token.text
        low = raw.lower()
        if low in PLURALIA_TANTUM:
            out = low
        else:
            is_plur = 'Number=Plur' in token.morph or low.endswith(('s', 'es', 'ies'))
            if is_plur:
                must_force = low in MUST_SINGULARIZE
                out = singularize_noun_surface_only(raw, force=must_force).lower()
            else:
                out = final_lemma
        out = map_demonym_minimal(out)
        return out
    mapped = map_demonym_minimal(final_lemma)
    return mapped

def normalize_text_for_spacy(text: str) -> str:
    if not isinstance(text, str):
        return ''
    text = re.sub('(?<=[a-zA-Z])-(?=[a-zA-Z])', '_', text)
    text = re.sub('-{2,}', ' ', text)
    text = re.sub('\\s+', ' ', text)
    return text.strip()
