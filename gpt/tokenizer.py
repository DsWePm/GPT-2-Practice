SPECIAL_TOKENS = ['<PAD>', '<UNK>', '<EOS>']


class Tokenizer:
    # Tokenizer 只负责一件事：拥有词表 + 文本↔id 的翻译（encode/decode）。
    # 切块、加 EOS、组 batch 属于数据管道，不放这里（单一职责）。
    def __init__(self, ds):
        # 第 1 趟：遍历所有文章，收集全部不同字符，建词表
        chars = set()
        for text in ds['content']:
            chars.update(text)   # set.update 逐字符去重加入

        fullChars = sorted(chars)
        allTokens = SPECIAL_TOKENS + fullChars   # 特殊 token 固定放最前，id 固定

        self.vocabTable = dict(zip(range(len(allTokens)), allTokens))   # id -> char
        self.charToIndex = dict(zip(allTokens, range(len(allTokens))))  # char -> id
        self.SPECIAL_TOKENS_INDEX = dict(zip(SPECIAL_TOKENS, range(len(SPECIAL_TOKENS))))

    # 词表大小（含特殊 token）；用 property，对 __init__ 和 from_vocab 两种构造都有效
    @property
    def size_vocab(self):
        return len(self.vocabTable)

    # index -> char
    def getChar(self, index: int):
        return self.vocabTable.get(index, '<UNK>')

    # char -> index
    def getIndex(self, key:str):
        return self.charToIndex.get(key, self.SPECIAL_TOKENS_INDEX['<UNK>'])

    # Encoding
    def encode(self, text):
        return [self.getIndex(c) for c in text]

    # Decoding
    def decode(self, ids):
        return ''.join(self.getChar(i) for i in ids)

    # 缓存基础设施：从已保存的词表（按 id 顺序的 token 列表）重建 tokenizer，
    # 用 __new__ 绕过 __init__，避免重新扫描整个数据集。
    @classmethod
    def from_vocab(cls, tokens):
        obj = cls.__new__(cls)
        obj.vocabTable = dict(enumerate(tokens))            # id -> char
        obj.charToIndex = {t: i for i, t in enumerate(tokens)}  # char -> id
        obj.SPECIAL_TOKENS_INDEX = dict(zip(SPECIAL_TOKENS, range(len(SPECIAL_TOKENS))))
        return obj

# {'id': Value('string'), 'title': Value('string'), 'content': Value('string')}
# print(ds.features)
# print(ds[0])