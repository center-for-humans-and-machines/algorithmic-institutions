def test_works_get_their_records(frames):
    citations = frames["citations"]
    fehr = citations[citations.work == "doi:10.1/fehr"]
    assert (
        len(fehr) == 3
        and fehr.found.all()
        and (fehr.last_names == "Fehr;Gaechter").all()
    )
    unresolved = citations[citations.work == "unresolved:someone"].iloc[0]
    assert not unresolved.found and unresolved.title.startswith("Someone")
    assert unresolved.checked == "untraceable" and (fehr.checked == "real").all()
    assert citations.work.isna().sum() == len(citations) - 4
