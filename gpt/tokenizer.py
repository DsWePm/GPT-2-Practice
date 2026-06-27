SPECIAL_TOKENS = ['<PAD>', '<UNK>', '<EOS>']
SPECIAL_TOKENS_INDEX = dict(zip(SPECIAL_TOKENS, range(len(SPECIAL_TOKENS))))

class Tokenizer:

    def __init__(self, ds):
        # Vocab table
        chars = set()
        for text in ds['content']:
            chars.update(text)

        fullChars = sorted(chars)

        allTokens = SPECIAL_TOKENS + fullChars

        self.vocabTable = dict(zip(range(len(allTokens)), allTokens))
        self.charToIndex = dict(zip(allTokens, range(len(allTokens))))

    # index -> char
    def getChar(self, index: int):
        return self.vocabTable.get(index, '<UNK>')

    # char -> index
    def getIndex(self, key:str):
        return self.charToIndex.get(key, SPECIAL_TOKENS_INDEX['<UNK>'])

    # Encoding
    def encode(self, text):
        return [self.getIndex(c) for c in text]

    # Decoding
    def decode(self, ids):
        return ''.join(self.getChar(i) for i in ids)

# {'id': Value('string'), 'title': Value('string'), 'content': Value('string')}
# print(ds.features)
# print(ds[0])