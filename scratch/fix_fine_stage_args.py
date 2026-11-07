from pathlib import Path

def patch(file_path: Path):
    text = file_path.read_text(encoding='utf-8')
    text = text.replace('\r\n', '\n')

    old_call = '''        fourier_head=fourier_head,
        fourier_optimizer=fourier_optimizer,
    )
    if camera_offsets_module is not None:'''

    new_call = '''        fourier_head=fourier_head,
        fourier_optimizer=fourier_optimizer,
        motion_components=motion_components,
        motion_components_optimizer=motion_components_optimizer,
        split_merge_controller=split_merge_controller,
    )
    if camera_offsets_module is not None:'''

    assert old_call in text, f"old_call not found in {file_path}"
    text = text.replace(old_call, new_call, 1)
    file_path.write_text(text, encoding='utf-8')
    print(f"Successfully patched {file_path}")

if __name__ == '__main__':
    patch(Path('core/train.py'))
    patch(Path('orchestrator/pipeline/vendored/cuda/train.py'))
