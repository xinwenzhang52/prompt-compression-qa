# Example questions: bm25 at 25% retention

Set `eval`, model `haiku`, prompt `v2`. Chosen at random (seed 0) inside each category.
The evidence chunk is a BM25 guess (question + correct option), not an annotation.

## 1. bm25 keeps the evidence that truncation loses

354 questions in this category.

### `20041_L1MZ3RS4_3` (hard), from "Vulgar Keynesians"

**Question.** What does the author think is not possible to ensure?

- A. More unemployed people will be linked with greater savings
- B. Less savings due to low interest rates will translate to more investments  **(correct)**
- C. Investments will always increase in the long run
- D. Keynes’ theories are still relevant to the economy today

| Input | Reply | Result | Evidence chunk |
|---|---|---|---|
| full article | `B` | right | kept |
| trunc_head 25% | `The passage's question asks what the author thinks cannot` | wrong | dropped |
| bm25 25% | `B` | right | kept |

**Evidence chunk** (chunk 17 of 23 (72% into the article)): To justify the claim that savings are actually bad for growth (as opposed to the quite different, more reasonable position that they are not as crucial as some would claim), you must convincingly argue that the Fed is impotent--that it cannot, by lowering interest rates, ensure that an increase in desired savings gets translated into higher investment.

bm25 kept chunks [6, 11, 17, 18, 20, 21] of 23 (551 of 2250 tokens).

### `51483_9DX3EDKN_5` (hard), from "The Reluctant Heroes"

**Question.** Who does Chapman want to visit when he returns to Earth?

- A. no one - he wants to sit alone in a room over Times Square
- B. his wife
- C. Ginny  **(correct)**
- D. his mother

| Input | Reply | Result | Evidence chunk |
|---|---|---|---|
| full article | `C` | right | kept |
| trunc_head 25% | `I don't see any of these answers supported in the passage.` | wrong | dropped |
| bm25 25% | `C` | right | kept |

**Evidence chunk** (chunk 54 of 64 (84% into the article)): Donley and the others were all over them. How was it back on Earth? Who had won the series? Was so-and-so still teaching at the university? What was the international situation? Was the sky still blue, was the grass still green, did the leaves still turn color in the autumn, did people still love and cry and were there still people who didn't know what an atom was and didn't give a damn? Chapman h...

bm25 kept chunks [2, 5, 9, 12, 17, 19, 33, 35, 36, 41, 42, 47, 48, 50, 54, 60] of 64 (1640 of 6682 tokens).

### `52855_3OS4Y95O_2` (easy), from "The Star-Sent Knaves"

**Question.** What was unique about Manny and Fiorello’s boss?

- A. He was an octopus.
- B. He had the head of an alligator and the body of a giraffe.
- C. He was an art collector.
- D. He had eighteen fingers.  **(correct)**

| Input | Reply | Result | Evidence chunk |
|---|---|---|---|
| full article | `D` | right | kept |
| trunc_head 25% | `C?` | wrong | dropped |
| bm25 25% | `D` | right | kept |

**Evidence chunk** (chunk 52 of 66 (78% into the article)): The Vegan flexed all eighteen fingers, drummed his tentacles under the desk, and rolled one eye, bugging the other at Dan. "Whereas, on the other hand," Blote's bass voice went on, "you and me got the basis of a sweet deal. You supply the machine, and I fix you up with an abundance of the local medium of exchange. Equitable enough, I should say. What about it, Dan?" "Ah, let me see," Dan temporize...

bm25 kept chunks [1, 12, 17, 18, 19, 20, 21, 22, 23, 24, 25, 38, 44, 46, 50, 52] of 66 (1696 of 7045 tokens).

## 2. Compression removed the evidence

68 questions in this category.

### `31599_Z1URZQTV_4` (easy), from "To Remember Charlie By"

**Question.** Joey's lack of emotion concerning the loss of Charley

- A. shows that he was brought up not to show emotion.
- B. shows that Joey is emotionally stunted and that, on top of Polio, he suffers from other ailments.
- C. shows that he has already lost so much in his life that he can't even cry over the loss of his dog.
- D. shows that he cannot, for whatever reason, admit that he is gone.  If Charlie is gone, then his hope is shattered, and he has no reason to even get up out of bed any longer.  **(correct)**

| Input | Reply | Result | Evidence chunk |
|---|---|---|---|
| full article | `D` | right | kept |
| trunc_head 25% | `D?` | right | dropped |
| bm25 25% | `C?` | wrong | dropped |

**Evidence chunk** (chunk 30 of 77 (38% into the article)): "Charlie was more than just a dog to him," Doc said. "He was a sort of symbol because he offered the kid two things that no one else in the world could—security and independence. With Charlie keeping him company he felt secure, and he was independent of the kids who could run and play because he had Charlie to play with. If he took another dog now he'd be giving up more than Charlie. He'd be givin...

bm25 kept chunks [1, 3, 7, 22, 27, 34, 35, 37, 41, 49, 53, 54, 57, 58, 63, 68, 69, 77] of 77 (1820 of 7506 tokens).

### `99905_RJIO1V5X_9` (hard), from "Going off track"

**Question.** Which of these is NOT a resting place of a Birmingham Maglev car?

- A. Railworld
- B. Warwickshire
- C. Derby Research Centre  **(correct)**
- D. National Rail Museum

| Input | Reply | Result | Evidence chunk |
|---|---|---|---|
| full article | `C` | right | kept |
| trunc_head 25% | `A` | wrong | dropped |
| bm25 25% | `B?` | wrong | dropped |

**Evidence chunk** (chunk 9 of 26 (33% into the article)): Bob Gwynne, associate curator of collections and research at the National Rail Museum in York, says: "British Rail's Derby Research Centre, founded in 1964, was arguably the world's leading rail research facility when it was in full operation. An understanding of the wheel and rail interface comes from there, as does the first tilting train, a new railbus, high-speed freight wagons, computer-contr...

bm25 kept chunks [4, 11, 20, 21, 22, 25] of 26 (632 of 2764 tokens).

### `99915_WLTSM0QE_9` (hard), from "The forests bear the carbon"

**Question.** What is the least valuable native tree in Kumaon?

- A. Cedars
- B. We do not know from the article  **(correct)**
- C. Nettles
- D. Cypress

| Input | Reply | Result | Evidence chunk |
|---|---|---|---|
| full article | `B?` | right | kept |
| trunc_head 25% | `B` | right | dropped |
| bm25 25% | `D` | wrong | dropped |

**Evidence chunk** (chunk 45 of 45 (99% into the article)): As the world fights over how best to tackle climate change – over how, more importantly, to get any of the world's big polluters to do anything differently – a battle about how this global phenomenon should be understood and dealt with takes place in the foothills of the Himalayas. "Darkly funny?" I ask Rai for his assessment. "Yeah, gallows humour." This article was originally published on TheLon...

bm25 kept chunks [3, 6, 15, 17, 18, 28, 29, 32, 36, 39, 40] of 45 (1109 of 4566 tokens).

## 3. The evidence was kept, but the answer is still wrong

287 questions in this category.

### `51395_9PYVRG7M_2` (hard), from "Survival Type"

**Question.** What is Lanceford’s best chance for survival?

- A. He knows he can not survive after he is in anaphylactic shock
- B. Sending a radio signal to the Base
- C. Asking for help  **(correct)**
- D. Setting up the satellite messenger service antenna

| Input | Reply | Result | Evidence chunk |
|---|---|---|---|
| full article | `C` | right | kept |
| trunc_head 25% | `B?` | wrong | dropped |
| bm25 25% | `D` | wrong | kept |

**Evidence chunk** (chunk 57 of 71 (80% into the article)): He scratched his head and pulled thoughtfully at one of his short ears. It was his duty to help Lanceford, but how could he? The Earthman had denied his help for weeks, and Niobians simply didn't disregard another's wishes. Kron scowled, the action lending a ferocious cast to his doglike face. Tolerance was a custom hallowed by ages of practice. It went to extremes—even with life at stake, a perso...

bm25 kept chunks [1, 12, 21, 22, 23, 31, 46, 49, 50, 54, 57, 61, 62, 64, 68, 69] of 71 (1659 of 6785 tokens).

### `61434_J9JTAFPH_1` (easy), from "Mightiest Qorn"

**Question.** According to Ambassador Nithworth, who are the Qornt?

- A. They are the inhabitants of the next planet that they plan to overtake.
- B. An alien race who are known to be mediators amongst warring nations.
- C. They are gods and should be feared.
- D. An alien race that was very violent but somehow disappeared several centuries before.  **(correct)**

| Input | Reply | Result | Evidence chunk |
|---|---|---|---|
| full article | `D` | right | kept |
| trunc_head 25% | `D` | right | kept |
| bm25 25% | `A?` | wrong | kept |

**Evidence chunk** (chunk 1 of 77 (1% into the article)): MIGHTIEST QORN BY KEITH LAUMER Sly, brave and truculent, the Qornt held all humans in contempt—except one! [Transcriber's Note: This etext was produced from Worlds of If Science Fiction, July 1963. Extensive research did not uncover any evidence that the U.S. copyright on this publication was renewed.] I Ambassador Nitworth glowered across his mirror-polished, nine-foot platinum desk at his assemb...

bm25 kept chunks [1, 4, 5, 11, 19, 22, 23, 24, 25, 26, 30, 34, 36, 47, 65, 71, 72, 76] of 77 (1987 of 8096 tokens).

### `63473_1VIHQ8TY_7` (easy), from "Dust Unto Dust"

**Question.** What does the crew find that somehow makes them all start to think of ways to escape?

- A. a book from their home planet.
- B. The switchboard.  **(correct)**
- C. instructions from those before them.
- D. seedpods.

| Input | Reply | Result | Evidence chunk |
|---|---|---|---|
| full article | `B` | right | kept |
| trunc_head 25% | `C?` | wrong | dropped |
| bm25 25% | `D?` | wrong | kept |

**Evidence chunk** (chunk 26 of 63 (40% into the article)): He directed his flashlight at Rodney's thin, pale face. "What do you think you're doing?" "We have to find out what all this stuff's for!" "Going at it blindly, we'd probably execute ourselves." "We've got to—" "No!" Then, more quietly—"We still have eleven hours to find a way out."

bm25 kept chunks [6, 8, 10, 11, 12, 26, 28, 30, 32, 33, 41, 45, 47, 49, 50, 63] of 63 (1647 of 6757 tokens).

## 4. Right after compression, wrong with the full article

103 questions in this category.

### `23104_SRUMQVUD_5` (hard), from "The Blue Tower"

**Question.** Why is Belphin controlling Earth?

- A. He wants to make lives better for humans
- B. He wants to weaken the human race
- C. He wants to rule
- D. We never learn  **(correct)**

| Input | Reply | Result | Evidence chunk |
|---|---|---|---|
| full article | `A?` | wrong | kept |
| trunc_head 25% | `A?` | wrong | kept |
| bm25 25% | `D` | right | kept |

**Evidence chunk** (chunk 7 of 68 (10% into the article)): "We know ," the Belphin said, gazing reverently across the city to the blue spire of the tower where The Belphin of Belphins dwelt, in constant communication with every member of his race at all times, or so they said. "That is why we were placed in charge of humanity. Someday you, too, may advance to the point where you know , and we shall return whence we came."

bm25 kept chunks [7, 9, 15, 17, 21, 25, 32, 33, 35, 45, 58, 59, 60, 61, 64, 68] of 68 (1717 of 6983 tokens).

### `51461_OV4JLLBG_2` (hard), from "A Pail of Air"

**Question.** How many people are left alive on Earth?

- A. a number of people in various places  **(correct)**
- B. Only the boy
- C. Only the boy, his family, and some people in New Mexico
- D. Only the boy, his mom, his dad, and his sister

| Input | Reply | Result | Evidence chunk |
|---|---|---|---|
| full article | `C` | wrong | kept |
| trunc_head 25% | `D` | wrong | dropped |
| bm25 25% | `A?` | right | kept |

**Evidence chunk** (chunk 38 of 74 (51% into the article)): You know, I find it hard to believe in the way those people felt, any more than I can believe in the swarming number of them. Imagine people getting ready for the horrible sort of war they were cooking up. Wanting it even, or at least wishing it were over so as to end their nervousness. As if all folks didn't have to hang together and pool every bit of warmth just to keep alive. And how can they h...

bm25 kept chunks [15, 21, 28, 29, 30, 37, 38, 39, 40, 41, 43, 44, 46, 50, 55, 57, 60, 70, 72] of 74 (1784 of 7307 tokens).

### `62382_0ORSPEA2_6` (hard), from "Thralls of the Endless Night"

**Question.** What do we find out about about the Officers through the course of the story:

- A. They protect the plain and the people living on it  **(correct)**
- B. They are secretly allied with Piruts and staged the raid
- C. They are conquering Pirut territory
- D. They are at war with the Hans

| Input | Reply | Result | Evidence chunk |
|---|---|---|---|
| full article | `B?` | wrong | kept |
| trunc_head 25% | `D?` | wrong | dropped |
| bm25 25% | `A?` | right | kept |

**Evidence chunk** (chunk 17 of 61 (27% into the article)): "Not when we can see 'em, no. Of course not. But how do we know they haven't got ways of getting into the Ship that don't show from the plain? Jakk says a lot goes on that we don't know about." He got up, forcing his belief at them with his big square hands. "There must be something in the Ship that they don't want us to have. Something valuable, something they want to keep for themselves. What el...

bm25 kept chunks [13, 16, 17, 18, 27, 31, 32, 36, 37, 38, 39, 53, 54, 58, 59] of 61 (1602 of 6525 tokens).

