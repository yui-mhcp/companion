/*
 * A VRM, made ready for a modest device. The images are decoded by `createImageBitmap(blob)` : the standard loader of three
 * reads them by `fetch("blob:…")`, which the policy of the pages refuses (the model would have no texture).
 */
import * as T from "/static/vendor/three-0.188.0-vrm-3.7.0.js";

function imagePlugin(parser) {
  parser.loadImageSource = function (index) {
    if (this.sourceCache[index]) return this.sourceCache[index].then((texture) => texture.clone());
    const image = this.json.images[index];
    this.sourceCache[index] = this.getDependency("bufferView", image.bufferView).then(async (data) => {
      const bitmap = await createImageBitmap(new Blob([data], { type: image.mimeType }), {
        colorSpaceConversion: "none", premultiplyAlpha: "none"
      });
      const texture = new T.Texture(bitmap);
      texture.flipY = false;
      texture.needsUpdate = true;
      texture.userData.mimeType = image.mimeType;
      return texture;
    });
    return this.sourceCache[index];
  };
  return { name: "bitmap-images" };
}

/*
 * The expressions, composed from the morphs of VRoid : [the eyebrows and the eyes, the mouth]. The mouth is apart, for the
 * speech to replace it without losing the emotion.
 */
export const EMOTIONS = {
  neutral:   [{}, {}],
  happy:     [{ BRW_Fun: 0.7, EYE_Fun: 0.45 }, { MTH_Fun: 0.75 }],
  joy:       [{ BRW_Joy: 0.9, EYE_Joy: 0.95 }, { MTH_Joy: 0.6 }],
  sad:       [{ BRW_Sorrow: 0.9, EYE_Sorrow: 0.8 }, { MTH_Sorrow: 0.45, MTH_Down: 0.4 }],
  angry:     [{ BRW_Angry: 0.8, EYE_Angry: 0.7 }, { MTH_Angry: 0.5 }],
  surprised: [{ BRW_Surprised: 0.9, EYE_Surprised: 0.7, EYE_Spread: 0.3 }, { MTH_O: 0.35, MTH_Small: 0.3 }],
  thinking:  [{ BRW_Sorrow: 0.35, BRW_Fun: 0.2, EYE_Natural: 0.4 }, { MTH_Small: 0.55, MTH_Up: 0.2 }],
  tender:    [{ BRW_Joy: 0.5, EYE_Fun: 0.65 }, { MTH_Fun: 0.55 }],
  sorry:     [{ BRW_Sorrow: 0.8, EYE_Sorrow: 0.3 }, { MTH_Small: 0.3, MTH_Down: 0.2 }],
  pout:      [{ BRW_Angry: 0.45, EYE_Natural: 0.35 }, { MTH_Small: 0.7, MTH_Down: 0.5 }]
};
export const VISEMES = ["aa", "ih", "ou", "ee", "oh"];

function addEmotions(vrm) {
  const meshes = [];
  vrm.scene.traverse((node) => {
    if (node.morphTargetDictionary && "Fcl_BRW_Fun" in node.morphTargetDictionary) meshes.push(node);
  });
  if (!meshes.length) return;           // not a face of VRoid : no emotion, the rest works
  for (const [name, parts] of Object.entries(EMOTIONS)) parts.forEach((binds, i) => {
    const expression = new T.VRMExpression((i ? "mouth_" : "eyes_") + name);
    for (const [morph, weight] of Object.entries(binds)) {
      const index = meshes[0].morphTargetDictionary["Fcl_" + morph];
      if (index !== undefined) expression.addBind(new T.VRMExpressionMorphTargetBind({ primitives: meshes, index, weight }));
    }
    vrm.scene.add(expression);
    vrm.expressionManager.registerExpression(expression);
  });
}

async function fetchBuffer(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(url + " : " + response.status);
  return response.arrayBuffer();
}

export async function loadModel(url) {
  const loader = new T.GLTFLoader();
  loader.register(imagePlugin);
  loader.register((parser) => new T.VRMLoaderPlugin(parser));
  const gltf = await loader.parseAsync(await fetchBuffer(url), ""), vrm = gltf.userData.vrm;
  if (!vrm) throw new Error(url + " : not a VRM");
  T.VRMUtils.removeUnnecessaryVertices(gltf.scene);
  T.VRMUtils.combineSkeletons(gltf.scene);
  addEmotions(vrm);
  T.VRMUtils.combineMorphs(vrm);
  vrm.scene.traverse((node) => { node.frustumCulled = false; });
  return vrm;
}

export function disposeModel(vrm) {
  vrm.scene.removeFromParent();
  T.VRMUtils.deepDispose(vrm.scene);
}

/* The animations (VRMA), the same for every outfit : loaded once. */
const motions = new Map();

export function loadMotion(url) {
  if (!motions.has(url)) {
    const loader = new T.GLTFLoader();
    loader.register((parser) => new T.VRMAnimationLoaderPlugin(parser));
    const motion = fetchBuffer(url).then((data) => loader.parseAsync(data, "")).then((gltf) => gltf.userData.vrmAnimations[0]);
    motions.set(url, motion);
    motion.catch(() => motions.delete(url));    // asked again by the next outfit
  }
  return motions.get(url);
}
