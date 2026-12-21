import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import PropTypes from "prop-types";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";

const SKIN = 0xd9b8a0;
const LOOP = 0x2563eb;
const LOOP_HOT = 0xf97316;
const LENGTHS = new Set(["height", "shoulder_crotch", "arm", "inside_leg", "shoulder_breadth"]);

/**
 * Renders one body mesh (positions in metres) plus its measurement loops.
 * `upAxis` is the model's vertical axis: Anny is z-up, SMPL-X is y-up.
 */
const BodyView = forwardRef(function BodyView({ positions, faces, upAxis, loops, showLoops, highlight }, ref) {
  const containerRef = useRef(null);
  const three = useRef(null);

  useEffect(() => {
    const container = containerRef.current;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf4f5f7);
    const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
    camera.position.set(0.6, 1.0, 3.6);
    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0.9, 0);
    controls.enableDamping = true;

    scene.add(new THREE.HemisphereLight(0xffffff, 0x8d8d8d, 2.2));
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(-2, 4, 3);
    scene.add(key);
    const grid = new THREE.GridHelper(4, 20, 0xcbd5e1, 0xe2e8f0);
    scene.add(grid);

    // Body group: converts the model frame to y-up and stands the body on the floor.
    const group = new THREE.Group();
    scene.add(group);
    const mesh = new THREE.Mesh(
      new THREE.BufferGeometry(),
      // Polygon offset pushes the skin back slightly so loops lying on the surface are not z-fighting.
      new THREE.MeshStandardMaterial({ color: SKIN, roughness: 0.75, metalness: 0, polygonOffset: true,
        polygonOffsetFactor: 1, polygonOffsetUnits: 1 }),
    );
    mesh.name = "body";
    group.add(mesh);
    const loopGroup = new THREE.Group();
    group.add(loopGroup);

    const resize = () => {
      const { clientWidth: w, clientHeight: h } = container;
      if (!w || !h) return;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(container);
    resize();
    renderer.setAnimationLoop(() => {
      controls.update();
      renderer.render(scene, camera);
    });
    three.current = { scene, camera, controls, renderer, group, mesh, loopGroup };
    return () => {
      observer.disconnect();
      renderer.setAnimationLoop(null);
      renderer.dispose();
      controls.dispose();
      container.removeChild(renderer.domElement);
    };
  }, []);

  // Mesh topology.
  useEffect(() => {
    if (!faces) return;
    const { mesh } = three.current;
    mesh.geometry.dispose();
    const geometry = new THREE.BufferGeometry();
    geometry.setIndex(new THREE.BufferAttribute(faces, 1));
    mesh.geometry = geometry;
  }, [faces]);

  // Vertex positions (every fit).
  useEffect(() => {
    if (!positions || !faces) return;
    const { mesh, group, controls } = three.current;
    const geometry = mesh.geometry;
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.computeVertexNormals();
    geometry.computeBoundingBox();
    // three.js caches the bounding sphere used for frustum culling. If a frame rendered while the geometry
    // had faces but no positions, it cached an empty sphere and the body would be culled forever.
    geometry.computeBoundingSphere();
    group.rotation.set(upAxis === "z" ? -Math.PI / 2 : 0, 0, 0);
    group.position.set(0, 0, 0);
    group.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(mesh);
    group.position.set(-(box.min.x + box.max.x) / 2, -box.min.y, -(box.min.z + box.max.z) / 2);
    controls.target.set(0, (box.max.y - box.min.y) * 0.52, 0);
  }, [positions, faces, upAxis]);

  // Measurement loops.
  useEffect(() => {
    const { loopGroup } = three.current;
    loopGroup.children.forEach((c) => c.geometry.dispose());
    loopGroup.clear();
    if (!loops || !showLoops) return;
    for (const [name, pts] of Object.entries(loops)) {
      // Circumferences always; straight lengths only while highlighted (they cut through the body).
      if (!pts || name === "weight" || (LENGTHS.has(name) && name !== highlight)) continue;
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(pts, 3));
      const hot = name === highlight;
      const material = new THREE.LineBasicMaterial({ color: hot ? LOOP_HOT : LOOP, depthTest: !hot, transparent: true,
        opacity: highlight && !hot ? 0.35 : 1 });
      const line = LENGTHS.has(name) ? new THREE.Line(geometry, material) : new THREE.LineLoop(geometry, material);
      line.renderOrder = hot ? 2 : 1;
      loopGroup.add(line);
    }
  }, [loops, showLoops, highlight]);

  useImperativeHandle(ref, () => ({
    /** Binary glTF of the body mesh (model frame converted to y-up, metres). */
    exportGlb: () => new Promise((resolve, reject) => {
      const { mesh, group } = three.current;
      const out = new THREE.Mesh(mesh.geometry.clone(), mesh.material);
      out.geometry.applyMatrix4(new THREE.Matrix4().makeRotationFromEuler(group.rotation));
      out.name = "body";
      new GLTFExporter().parse(out, resolve, reject, { binary: true });
    }),
  }), []);

  return <div ref={containerRef} className="h-full w-full" />;
});

BodyView.propTypes = {
  positions: PropTypes.instanceOf(Float32Array),
  faces: PropTypes.instanceOf(Uint32Array),
  upAxis: PropTypes.oneOf(["y", "z"]).isRequired,
  loops: PropTypes.object,
  showLoops: PropTypes.bool,
  highlight: PropTypes.string,
};

export default BodyView;
