/*
 * What the conversation asks of the avatar : the state told by the app → its look, its face and its body. The gestures are
 * the business of the director.
 *   gaze : where it looks (see Face.setGaze) ; talk : the weight of the hands of the speech ; lean : towards the user (degrees) ;
 *   calm : 1 for the breath of the sleep
 */
export const MOODS = {
  idle:      { gaze: "wander", emotion: "happy", intensity: 0.2 },
  asleep:    { gaze: "closed", emotion: "neutral", calm: 1 },
  waking:    { gaze: "user", emotion: "happy", intensity: 0.5 },
  listening: { gaze: "page", emotion: "happy", intensity: 0.25, lean: 3 },
  thinking:  { gaze: "user", emotion: "happy", intensity: 0.3 },
  reading:   { gaze: "read", emotion: "neutral", lean: 2 },
  writing:   { gaze: "user", emotion: "happy", intensity: 0.6, talk: 0.6 },
  speaking:  { gaze: "user", emotion: "happy", intensity: 0.7, lean: 1, talk: 0.9 }
};
