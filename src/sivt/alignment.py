"""Paper III-D: second-level timestamp + visual content + comma, then newline/query."""
import math

PROMPT = "Can you tell me the authenticity of this video clip (Real or AI-generated)?"


def aligned_prompt(timestamps, prompt=PROMPT):
    """Return literal text and image indices grouped by original-video seconds.

    Existing tokenizer embeddings encode timestamps and punctuation; this does
    not introduce randomly initialized vocabulary into the frozen backbone.
    """
    if len(timestamps) == 0 or any(not math.isfinite(t) or t < 0 for t in timestamps):
        raise ValueError("Need nonnegative finite timestamps")
    if any(b < a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("Timestamps must be in temporal order")
    clips = []
    for index, timestamp in enumerate(timestamps):
        second = math.floor(timestamp)
        if not clips or clips[-1]["second"] != second:
            clips.append({"second": second, "indices": []})
        clips[-1]["indices"].append(index)
    text = "".join(f"[T:{c['second']}s]" + "<image>" * len(c["indices"]) + "," for c in clips)
    return text + "\n" + prompt, clips


def build_inputs(processor, images, timestamps, aligned=True):
    if len(images) != len(timestamps):
        raise ValueError("Every visual element must have a timestamp")
    if aligned:
        text, clips = aligned_prompt(list(timestamps))
    else:
        text, clips = "<image>" * len(images) + "\n" + PROMPT, []
    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [{"type": "text", "text": text}]},
    ]
    # Passing the decoded images directly prevents the default 1-fps video loader
    # from dropping inserted flow maps. Use a merge size of 2 for each element.
    from PIL import Image
    named_images = [("image", Image.fromarray(frame)) for frame in images]
    inputs = processor(conversation=conversation, images=named_images,
                       add_system_prompt=True, add_generation_prompt=True,
                       return_tensors="pt", images_kwargs={"merge_size": 2},
                       text_kwargs={"truncation": False})
    return inputs, {"text": text, "clips": clips, "visual_elements": len(images)}
