# Shrine

Infobox: Shrine
---------------

* **Type**: ?
* **Generation**: Marsh  
  Sludge Plains
 Map Icon  

A Shrine in the Sludge Plains, spawning Swamp Hags

A Shrine in a Marsh, spawning Blood Snails

*"These shrines...are found in the most despicably creepy of places. Vast flats of nothing but mud that wants to swallow you and sludge that clings to you, pulling you down...ugh."*

> *-From Explorer's Entries: Dungeon Shrine*

**Shrines** are structures that generate occasionally in Marsh and Sludge Plains biomes. They are small constructs that contain a single central spawner, as well as a single chest with loot.

Shrines have a world location that identifies the area they take up, as well as a title that appears briefly to players who approach them.

Contents
--------

* 1 Composition
* 2 Mobs
* 3 Loot
* 4 History

Composition
-----------

Shrines consist of:

* Betweenstone Bricks
* Betweenstone Brick Slab
* Betweenstone Brick Stairs
* Betweenstone Tiles
* Chiseled Betweenstone
* Weedwood Chest, next to the spawner
* Monster Spawner, in the center

Mobs
----

The Monster Spawner in a Shrine is capable of spawning Swamp Hags, Wights, Blood Snails, Termites, or Leeches.

The Monster Spawner will have slightly different properties, depending on which mob is being spawned:

| Mob | Min. Spawn Delay | Max. Spawn Delay | Max. Entities | Check Range | Spawn Count | Spawn Range |
| --- | --- | --- | --- | --- | --- | --- |
| Swamp Hag | 200 ticks | 500 ticks | 4 | 8 blocks | 4 | 4 blocks |
| Wight | 400 ticks | 800 ticks | 2 | 8 blocks | 4 | 4 blocks |
| Blood Snail | 100 ticks | 400 ticks | 4 | 8 blocks | 4 | 4 blocks |
| Termite | 100 ticks | 300 ticks | 6 | 8 blocks | 4 | 4 blocks |
| Leech | 150 ticks | 500 ticks | 3 | 8 blocks | 4 | 4 blocks |

Min. Spawn Delay
:   The minimum amount of time after a spawn attempt before the next spawn attempt will start

Max. Spawn Delay
:   The maximum amount of time after a spawn attempt before the next spawn attempt will start

Max. Entities
:   The number of "nearby mobs" that causes a spawn attempt to fail.
:   A "nearby mob" is any mob of type <**Mob**> within a distance of <**Check Range**> from the Monster Spawner.
:   A mob's distance is the straight-line distance from the bottom-centre of the mob's hitbox to the centre of the Monster Spawner block.

Spawn Range
:   The maximum straight-line distance from the center of the Monster Spawner that a mob can attempt spawning at.

Additionally, a Shrine's Monster Spawner will not spawn a mob if it cannot snap it to solid ground.
This means a Shrine will never spawn a mob mid-air or in water.

Loot
----

The Chest in a Shrine uses spawner\_chest as its loot table.

History
-------

* Beta 3.5.0: Chest loot table changed from dungeon\_chest\_loot to spawner\_chest.
* Release 3.4.0: Now appears on Amate Maps with an icon.
* Beta 2.0.0:
  + Renamed to Shrine.
  + Spawner can now spawn Blood Snails, Leeches and Termites.
* **Beta 1.0.0**: Introduced as Shrine Dungeon.
