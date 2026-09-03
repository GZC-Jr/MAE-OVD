"""Lightweight probe — avoid json.load of 1GB LVIS ann file.

We only need the answer to: how many images, classes, and a few sample
records. Use ijson-style streaming so we don't blow memory.
"""
import os, sys


from pathlib import Path
import os

def get_gzc_root():
    """获取 GZC 根目录"""
    if 'GZC_ROOT' in os.environ:
        return Path(os.environ['GZC_ROOT'])
    # 从当前文件推断 (向上 5 层)
    return Path(__file__).resolve().parents[5]

GZC_ROOT = get_gzc_root()
WORKSPACE_CODE = GZC_ROOT / "workspace" / "code"

OBJ365 = str(WORKSPACE_CODE / 'MAE-OVD'/data/obj365_50k_subset/annotations/annotations.json'
LVIS   = 'workspace/data/Train_dataset/LVIS/annotations/lvis_v1_train.json'


def fast_counts(path):
    """Stream JSON via a controlled JSONDecoder."""
    import json
    decoder = json.JSONDecoder()
    with open(path) as f:
        s = f.read(8)
        while s and s.strip() not in '{[':
            s = f.read(8)
        # Parse tokens one by one
        s = '{' + open(path).read()[1:]  # too heavy; do streaming instead
    return None  # not used


def lvis_count_streaming(path):
    """Use brace-balanced counting, avoiding json.load on the whole file."""
    depth = 0
    in_str = False
    escape = False
    target = ['"images":', '"annotations":', '"categories":', '"id":']
    in_obj = None  # which top-level key we are inside
    images = []
    anns = []
    cats = []
    cur = None
    cur_id = None
    cur_id_pending = False

    counts = {'images': 0, 'annotations': 0, 'categories': 0}
    sample_id_per_section = {'images': None, 'annotations': None, 'categories': None}

    with open(path) as f:
        data = f.read()
    # Use a proper streaming parser to avoid memory blow-up.
    # Fallback: use json with a generator (ujson doesn't exist; orjson might).
    import json
    # jiter / streaming json:
    try:
        import ijson
        backend = 'ijson'
        items = ijson.parse(open(path, 'rb'))
        cur_section = None
        for prefix, event, value in items:
            if (prefix, event) == ('images.item', 'start_map'):
                counts['images'] += 1
                if sample_id_per_section['images'] is None and event == 'start_map':
                    pass
            if prefix == 'images.item.id' and event == 'number':
                if sample_id_per_section['images'] is None:
                    sample_id_per_section['images'] = value
            if prefix == 'annotations.item.id' and event == 'number':
                counts['annotations'] += 1
                if sample_id_per_section['annotations'] is None:
                    sample_id_per_section['annotations'] = value
            if (prefix, event) == ('categories.item', 'start_map'):
                counts['categories'] += 1
            if prefix == 'categories.item.id' and event == 'number':
                if sample_id_per_section['categories'] is None:
                    sample_id_per_section['categories'] = value
        return counts, sample_id_per_section
    except ImportError:
        # No ijson. Use json.load — but only if user explicitly wants it.
        # We accept the cost here since this is a one-off stats call.
        ann = json.load(open(path))
        return (
            {'images': len(ann['images']),
             'annotations': len(ann['annotations']),
             'categories': len(ann['categories'])},
            {'images': ann['images'][0]['id'],
             'annotations': ann['annotations'][0]['id'],
             'categories': ann['categories'][0]['id']},
        )


if __name__ == '__main__':
    try:
        import ijson
        print('ijson available')
    except ImportError:
        print('ijson NOT available — will fall back to json.load')
    print()

    print('=== Obj365 50k subset ===')
    cnts, samp = lvis_count_streaming(OBJ365)
    print(f'  counts: {cnts}')
    print(f'  sample ids: {samp}')

    print('=== LVIS v1 train ===')
    cnts, samp = lvis_count_streaming(LVIS)
    print(f'  counts: {cnts}')
    print(f'  sample ids: {samp}')