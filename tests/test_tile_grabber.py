"""TileGrabber — which tiles are worth grabbing for a given state."""

from plato_torch.tile_grabber import TileGrabber


def test_recommend_tiles_ranks_by_relevance():
    grabber = TileGrabber("room")
    grabber.observe_grab("state-a", ["aggression", "position"], reward=1.0)
    grabber.observe_grab("state-a", ["aggression"], reward=3.0)
    recs = grabber.recommend_tiles(
        "state-a", ["aggression", "position", "unknown"], top_k=2
    )
    assert len(recs) == 2
    assert recs[0][0] == "aggression"
    assert recs[0][1] > recs[1][1]


def test_unseen_tiles_score_zero():
    grabber = TileGrabber("room")
    recs = grabber.recommend_tiles("state-a", ["a", "b"], top_k=5)
    assert [r[0] for r in recs] == ["a", "b"]
    assert all(score == 0.0 for _, score in recs)


def test_tile_synergy_counts_cooccurrence():
    grabber = TileGrabber("room")
    grabber.observe_grab("state-a", ["x", "y"], reward=1.0)
    grabber.observe_grab("state-b", ["x"], reward=1.0)
    assert grabber.tile_synergy("x", "y") == 0.5


def test_save_and_load_round_trip(tmp_path):
    grabber = TileGrabber("room", ensign_dir=str(tmp_path))
    grabber.observe_grab("state-a", ["aggression"], reward=1.0)
    grabber.save()
    assert (tmp_path / "room" / "tile_grabber.json").exists()

    restored = TileGrabber("room", ensign_dir=str(tmp_path))
    restored.load()
    # The grabber keys its tables by state hash, so assert on the behaviour
    # that keying produces: the same tile is still the top recommendation.
    recs = restored.recommend_tiles("state-a", ["aggression"], top_k=1)
    assert recs[0][0] == "aggression"
    assert recs[0][1] == 1.0
