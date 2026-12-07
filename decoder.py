
import torch

from tokenizer import CharacterTokenizer


def greedy_decoder(logits, blank_id=0, output_lengths=None):

    tokenizer = CharacterTokenizer()

    predictions = torch.argmax(logits, dim=2)

    decoded_texts = []

    for batch_index, sequence in enumerate(predictions):

        # Ignore predictions beyond the actual audio length
        if output_lengths is not None:
            valid_length = int(output_lengths[batch_index].item())
            sequence = sequence[:valid_length]

        decoded_ids = []
        previous_id = None

        for token in sequence.tolist():

            # Collapse consecutive repeated tokens
            if token != previous_id:

                # Remove CTC blank tokens
                if token != blank_id:
                    decoded_ids.append(token)

            previous_id = token

        decoded_texts.append(
            tokenizer.decode(decoded_ids)
        )

    return decoded_texts
