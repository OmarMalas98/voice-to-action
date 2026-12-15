import unicodedata


class Diacritizer:
    def __init__(self):
        from catt_tashkeel import CATTEncoderOnly

        self.model = CATTEncoderOnly()

    @staticmethod
    def unmarked(value: str) -> str:
        return "".join(char for char in value if not (
            "\u0610" <= char <= "\u061a" or "\u064b" <= char <= "\u0652" or char == "\u0670"
        ) and unicodedata.category(char) != "Cf")

    def caption(self, transcript: str) -> str:
        # Preserve IDs, punctuation and code-switching even if CATT changes its input.
        result = self.model.do_tashkeel(transcript, verbose=False)
        return result if self.unmarked(result) == self.unmarked(transcript) else transcript
