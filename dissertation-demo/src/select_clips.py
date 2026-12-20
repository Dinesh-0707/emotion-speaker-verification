"""
Selects a small, portfolio-sized subset of LibriSpeech dev-clean: a handful
of speakers, a few clips each, drawn from different chapters (LibriSpeech's
closest analogue to "different recording sessions"), and copies them into
data/clips/ with a flat, readable naming scheme.

LibriSpeech (openslr.org/resources/12) is public domain / CC BY 4.0 and
built specifically for speaker recognition research — used here in place of
the original dissertation's YouTube/PBS scraping approach, which isn't
reproducible or licensing-clean for a public portfolio repo.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "data" / "LibriSpeech" / "dev-clean"
OUT_DIR = ROOT / "data" / "clips"

N_SPEAKERS = 6
CLIPS_PER_SPEAKER = 4


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    speaker_dirs = sorted([d for d in SRC_DIR.iterdir() if d.is_dir()])[:N_SPEAKERS]

    manifest = []
    for speaker_dir in speaker_dirs:
        speaker_id = speaker_dir.name
        flac_files = sorted(speaker_dir.rglob("*.flac"))
        # Spread picks across different chapters where possible
        chapters = {}
        for f in flac_files:
            chapters.setdefault(f.parent.name, []).append(f)

        picked = []
        chapter_list = list(chapters.values())
        i = 0
        while len(picked) < CLIPS_PER_SPEAKER and chapter_list:
            chapter = chapter_list[i % len(chapter_list)]
            if chapter:
                picked.append(chapter.pop(0))
            if not chapter:
                chapter_list.remove(chapter)
                if chapter_list:
                    i = i % len(chapter_list)
            else:
                i += 1

        for idx, f in enumerate(picked):
            chapter_id = f.parent.name
            out_name = f"{speaker_id}_{chapter_id}_{idx}.flac"
            shutil.copy(f, OUT_DIR / out_name)
            manifest.append({"speaker_id": speaker_id, "chapter_id": chapter_id, "file": out_name})
            print(f"{speaker_id}/{chapter_id} -> {out_name}")

    print(f"\nSelected {len(manifest)} clips across {len(speaker_dirs)} speakers -> {OUT_DIR}")


if __name__ == "__main__":
    main()
