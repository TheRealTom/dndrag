from dndrag.ingestion.chunker import chunk_document
from dndrag.ingestion.models import DocType, LoreMetadata, Visibility


def test_chunk_character_sheet_splits_by_numbered_entity() -> None:
    content = """## 1. 🪙 Obchodník
- **Třída:** Rogue 3
- **Životy (HP):** 21

## 2. ⚓ Námořník
- **Třída:** Fighter 3
- **Životy (HP):** 28
"""
    metadata = LoreMetadata(
        source="02_hratelne_postavy.md",
        doc_type=DocType.CHARACTER,
        campaign="Prokletí Mlžné Zátoky",
        visibility=Visibility.PLAYERS,
    )

    chunks_first = chunk_document(content, metadata)
    chunks_second = chunk_document(content, metadata)

    # 1. Splits into 2 atomic character chunks
    assert len(chunks_first) == 2
    assert "Obchodník" in chunks_first[0].text
    assert "Námořník" not in chunks_first[0].text
    assert "Námořník" in chunks_first[1].text

    # 2. Contextual header is prepended
    assert chunks_first[0].text.startswith(
        "[Campaign: Prokletí Mlžné Zátoky | Type: character | Session: 0 | Visibility: players | Section: 1. 🪙 Obchodník]"
    )

    # 3. Deterministic chunk IDs across runs
    assert [c.chunk_id for c in chunks_first] == [c.chunk_id for c in chunks_second]

    # 4. ChromaDB metadata only contains primitive types
    chroma_meta = chunks_first[0].metadata.to_chroma_dict()
    assert all(isinstance(v, (str, int, float, bool)) for v in chroma_meta.values())


def test_chunk_narrative_respects_max_chars_and_overlap():
    content = """### Dlouhý pravidla

Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed vel neque eu elit placerat iaculis. Praesent et ipsum lacus. Nullam sed commodo lacus. Duis sed feugiat metus, venenatis elementum massa. Vestibulum vitae bibendum est, quis imperdiet enim. Nunc ut egestas dolor. Suspendisse potenti. Donec in mollis libero, eget interdum sapien. Integer rhoncus, turpis et fringilla tempor, orci nisi cursus turpis, a gravida augue est vel leo. Mauris arcu sapien, congue interdum hendrerit at, iaculis eget libero. Vestibulum dignissim urna ac dolor rutrum condimentum. Nullam eget vulputate ante, sed ultricies lectus.

Sed nec metus sed dolor pretium malesuada. Vestibulum fermentum nibh pellentesque nunc luctus efficitur. Sed suscipit dictum lectus, a finibus ipsum pulvinar sit amet. Morbi aliquam sollicitudin nisl, vitae interdum mi suscipit at. Sed malesuada vitae erat sed lacinia. Praesent consectetur congue aliquet. Donec ornare cursus leo, quis pulvinar elit blandit ut. Maecenas quam lectus, iaculis quis lorem sed, ullamcorper elementum diam. Ut sed elit libero. Suspendisse consectetur lacus ut arcu hendrerit ornare. Curabitur posuere placerat dui, eget cursus erat lobortis vel. Donec eu vestibulum sapien. Aenean at dolor quis eros vulputate gravida sit amet in urna. Nunc mattis finibus maximus.

Curabitur rutrum tincidunt est sed porttitor. Praesent volutpat, lectus non consectetur molestie, leo libero interdum lacus, malesuada pharetra orci leo sit amet odio. Proin congue est non ex porta laoreet vel eu lorem. Integer sit amet nulla eget nunc sollicitudin pulvinar. Nullam blandit pretium pharetra. Donec vulputate quis nisi eu ultricies. Fusce ligula mi, efficitur vel erat eu, vehicula viverra urna. Phasellus interdum a lacus in tincidunt. Fusce at scelerisque lorem. Aenean at dignissim mi.

Praesent ornare eget purus vel pulvinar. Sed aliquet eget mauris id pretium. Vestibulum hendrerit tellus non dolor condimentum, in aliquam arcu dictum. Curabitur ac orci sodales, viverra tellus et, dignissim lorem. Sed in ante convallis, dapibus tortor at, tincidunt eros. Donec sodales, nibh eget tristique convallis, ipsum erat efficitur ipsum, nec dignissim sem purus a purus. Cras ante enim, tincidunt sed venenatis a, facilisis non ligula. Curabitur vestibulum nisi aliquet lacus consequat, id porta urna egestas. Donec a nibh urna. Quisque sit amet posuere velit. Pellentesque habitant morbi tristique senectus et netus et malesuada fames ac turpis egestas. Nulla facilisi. Nullam posuere justo eu felis fermentum, ut facilisis ex faucibus. Cras convallis ligula vitae aliquet sagittis. Sed vitae erat urna.

In varius mauris in metus venenatis, et lobortis ligula auctor. Vivamus tortor orci, fringilla quis facilisis sit amet, vehicula at dui. Fusce auctor dignissim elit, eget hendrerit lectus ullamcorper vel. Pellentesque interdum ut lectus et tristique. Maecenas scelerisque pulvinar cursus. Suspendisse volutpat sed lacus et rhoncus. Fusce sed lacus et tellus iaculis suscipit.

In hac habitasse platea dictumst. Sed pellentesque risus et dui pulvinar ornare. Quisque vel faucibus enim. Nulla ac nisl et risus fringilla congue. Quisque porttitor augue eros. Nullam tincidunt quis libero accumsan eleifend. In sit amet porta ex. Etiam sit amet vulputate nibh, at finibus lectus. Quisque et auctor quam, ac porttitor orci. Sed aliquam velit ante, dictum rutrum odio aliquet sed. Nullam sollicitudin tortor sed dolor pellentesque dapibus. Suspendisse ornare, quam sed dapibus lacinia, ex sapien bibendum ex, at consectetur quam quam sit amet tortor. Curabitur eu consectetur ex. Integer facilisis viverra eros, ac posuere nisl vestibulum a. Suspendisse vehicula diam vel dapibus mollis. Vestibulum enim odio, lacinia iaculis posuere luctus, efficitur a tellus.

Curabitur sit amet dignissim tellus. Integer in tortor cursus, auctor ligula ut, fringilla tellus. Nullam in porttitor diam. Quisque sed mattis felis. In hac habitasse platea dictumst. Curabitur in tortor consectetur, imperdiet mi sodales, dapibus eros. Cras congue varius lacus non bibendum. Aliquam elementum pellentesque lectus sed pellentesque. Mauris ac ipsum diam. Integer molestie purus eget nisi condimentum, ultricies interdum orci tempor. Etiam congue eget sem quis auctor. Vivamus dignissim ultricies feugiat. Donec quis felis posuere, ornare nulla vitae, imperdiet neque. Phasellus iaculis lacinia erat, at vestibulum enim auctor id. Morbi vulputate malesuada odio, et elementum sem vestibulum non. Maecenas id libero ipsum.

Cras ut semper ante. Sed maximus ex urna, non condimentum purus tempus nec. Vivamus eu ligula non augue rutrum vehicula. Donec ultrices, felis vel varius tempor, ipsum dui lobortis odio, placerat dignissim sapien felis vitae quam. Sed eget urna dui. Nulla vestibulum dui sem, pharetra mollis lorem interdum nec. Mauris bibendum urna eu fermentum ultrices. Maecenas eu metus urna.

In pretium tellus et varius aliquam. Etiam vulputate nulla odio, id bibendum nisl euismod vitae. Proin commodo viverra ex, eget bibendum libero condimentum eget. Nulla semper felis non tempus lobortis. Sed tempor eget magna non bibendum. In venenatis laoreet tempor. Sed cursus ipsum quis diam maximus volutpat. Praesent tincidunt, enim vel cursus tincidunt, enim eros mollis orci, vel dapibus diam mauris in ipsum.

In faucibus sapien vitae nisi faucibus ultricies. Donec ac risus eget erat viverra convallis. Sed tempor odio mollis, vulputate lectus sit amet, congue quam. Integer varius nulla eget mi porta faucibus. Nunc vel risus in massa elementum fermentum. Fusce vel rhoncus ipsum, ut pulvinar lectus. Phasellus ac nisi vel tellus faucibus luctus a efficitur ex. Pellentesque consequat aliquam leo a mollis. Orci varius natoque penatibus et magnis dis parturient montes, nascetur ridiculus mus. Integer sollicitudin aliquet lacus, ac viverra lorem congue vel
"""
    metadata = LoreMetadata(
        source="kampan.txt",
        doc_type=DocType.CAMPAIGN_STORY,
        campaign="Lalapapa",
        visibility=Visibility.DM,
    )

    chunks = chunk_document(content, metadata)

    assert len(chunks) > 1

    for i in range(1, len(chunks)):
        prev_body = chunks[i - 1].text.split("\n", 1)[1]
        curr_body = chunks[i].text.split("\n", 1)[1]

        assert len(prev_body) <= 1200
        assert len(curr_body) <= 1200

        expected_overlap = prev_body[-200:].strip()
        assert curr_body.startswith(expected_overlap)


def test_chunk_narrative_respects_max_chars_for_one_chunk():
    content = """### Krátký pribeh

Lorem ipsum dolor sit amet
"""
    metadata = LoreMetadata(
        source="kampan2.txt",
        doc_type=DocType.CAMPAIGN_STORY,
        campaign="Lalapapa2",
        visibility=Visibility.DM,
    )

    chunks = chunk_document(content, metadata)

    assert len(chunks) == 1

    curr_body = chunks[0].text.split("\n", 1)[1]

    assert len(curr_body) <= 1200
