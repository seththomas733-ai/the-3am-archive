# The 3AM Archive: daily run

Each run makes one original scary-story YouTube Short and schedules it through Buffer.
Seth Thomas owns the channel and approved fully automatic daily public posts.

## Fixed settings
- Buffer organization "My organization": `6b2415caecf688857fbb758a`.
- YouTube channel in Buffer: `6b24219fb77058c040feca99` (first connected as "6CLIPS", renamed The 3AM Archive).
  Check with Buffer `list_channels` that it is still connected. If it's gone or disconnected, stop and tell Seth.
- Format: vertical 1080x1920 Short, 55 to 85 seconds. Narrator Kokoro voice `am_onyx`, en-us, speed 0.9.
- Post time: 7:00 PM America/Chicago, Buffer mode `customScheduled`, `dueAt` today 19:00 with the offset
  from Buffer `get_account` currentTime (-06:00 in winter, -05:00 in summer). If it's already past 6:55 PM,
  use mode `shareNow` instead.
- YouTube metadata: type `short`, categoryId `24`, privacy `public`, madeForKids false, isAiGenerated true,
  notifySubscribers true. Post `text` = the story's description.

## Steps
1. Setup
   - `git clone --depth 1 https://github.com/seththomas733-ai/the-3am-archive /home/claude/the-3am-archive`
     (the repo is public, so no credentials are needed; call add_repo first if the clone is refused).
   - `bash /home/claude/the-3am-archive/setup.sh` installs the packages and the voice model in /home/claude/models.
   - Work on episodes in `/home/claude/episodes/NNN/`, outside the repo.
2. History and file number
   - Buffer `list_posts` with organizationId, channelIds [the channel], status ["sent","scheduled","sending"],
     first 100, sort dueAt desc. Every description starts with "Archive File NNN."
   - If a post is already scheduled or sent for today's date, a video is already out today: stop and do nothing.
   - The new file number is the highest NNN + 1. Also read `story_log.json` in the repo.
   - Don't repeat a premise, twist, setting or monster from any earlier title or description.
3. Write `/home/claude/episodes/NNN/story.json` in the same format as `file001_story.json`:
   - An original story only. Never retell or adapt Reddit posts, creepypastas, films, books or real crimes.
     No real people, no real addresses, nothing aimed at real groups.
   - 150 to 200 words over 12 to 18 short lines, in the first person and set in the present.
     Line 1 is the hook, and it has to work both as an opening sentence and as a title.
     The last line is the twist. Keep it PG-13: dread and implication, no gore.
   - Rotate the subgenre so the channel doesn't repeat itself: night shift / job rules, home intruder,
     text messages / phone, cabin / woods, road trip / gas station, childhood memory, roommate, babysitting,
     hotel / motel, hospital, small-town rule, apartment building, sleep paralysis, camping, elevator, lake / water.
   - Title of 70 characters or fewer, honest rather than clickbait. The description starts with "Archive File NNN."
     and ends with #shorts plus 3 or 4 more hashtags. Add tags.
   - 3 or 4 scenes. Use `sfx` cues (listed at the top of make_short.py) on 3 to 6 beats.
     Set "end_card" line1 to "ARCHIVE FILE NNN".
4. Visuals (`scenes.py` in the clone): reuse scenes that really fit, but every episode must also bring at
   least one new scene class (or a clearly new setting) drawn for this story. YouTube doesn't monetize
   channels whose videos look template-made and near-identical. Keep characters as silhouettes. Keep key
   shapes between y=300 and y=1500, and keep the caption band (around y=1160) readable.
5. Check before rendering:
   `python3 -I /home/claude/the-3am-archive/make_short.py /home/claude/episodes/NNN --models /home/claude/models --stills t1,t2,...`
   for 6 to 8 moments (one per scene plus every reveal). Look at every still with Read and fix anything broken,
   unreadable or unintentionally silly. Then run it again without `--stills` for the full video (about 2 minutes).
6. Check `final.mp4`: ffprobe shows 1080x1920, 30 fps, AAC audio, 55 to 85 s. Pull 3 frames with
   `ffmpeg -ss T -i final.mp4 -frames:v 1 f.jpg` and look at them. Never post a video you haven't looked at.
7. Post
   - `cp final.mp4 /mnt/user-data/outputs/fileNNN.mp4`, then `sync` it, then `sha256sum` it, as separate commands.
   - Buffer `upload_client_file` with that file reference, and wait until `list_assets` says ready.
   - Buffer `create_post`: channelId as above, schedulingType automatic, assets [{video: {id}}],
     text = description, metadata.youtube as above, mode and dueAt as above.
8. Record it: if you can push to the repo, commit the episode's story.json as `fileNNN_story.json`, any new
   scenes, and a new line in `story_log.json`. If the push is refused, skip this step; Buffer's post list is the record.
9. Tell Seth in one short message: the file number, the title, and when it goes live.

## If something fails
- Code or render errors: fix them and carry on.
- Buffer refuses the post, the channel is disconnected, or the queue is full: post nothing, and tell Seth
  exactly what Buffer said and what he needs to do.
- Never post more than one video a day. Never delete or edit old posts.
