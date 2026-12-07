
import re


class CharacterTokenizer:

    def __init__(self):

        # CTC blank must have ID 0
        self.blank_token = "<BLANK>"
        self.blank_id = 0

        # Character vocabulary
        self.characters = " ABCDEFGHIJKLMNOPQRSTUVWXYZ'"

        # Character IDs start from 1
        self.char_to_id = {
            char: index + 1
            for index, char in enumerate(self.characters)
        }

        self.id_to_char = {
            index: char
            for char, index in self.char_to_id.items()
        }

        self.num_classes = len(self.characters) + 1

    def normalize(self, text):

        text = text.upper()

        # Keep letters, spaces and apostrophes
        text = re.sub(r"[^A-Z ']", " ", text)

        # Remove repeated spaces
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def encode(self, text):

        text = self.normalize(text)

        return [
            self.char_to_id[char]
            for char in text
        ]

    def decode(self, ids):

        decoded = []

        for index in ids:

            if index == self.blank_id:
                continue

            if index in self.id_to_char:
                decoded.append(
                    self.id_to_char[index]
                )

        return "".join(decoded)
