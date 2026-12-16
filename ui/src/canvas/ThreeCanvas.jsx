import { useEffect, useRef } from 'react';
import PropTypes from 'prop-types';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

const ThreeCanvas = ({ glb }) => {
    const containerRef = useRef(null);
    const sceneRef = useRef(null);
    const bodyRef = useRef(null);

    useEffect(() => {
        const container = containerRef.current;
        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0x1f2430);
        sceneRef.current = scene;

        const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
        camera.position.set(0, 1.1, 3.2);

        const renderer = new THREE.WebGLRenderer({ antialias: true });
        renderer.setPixelRatio(window.devicePixelRatio);
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        container.appendChild(renderer.domElement);

        const controls = new OrbitControls(camera, renderer.domElement);
        controls.target.set(0, 0.9, 0);
        controls.enableDamping = true;

        scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 1.5));
        const dirLight = new THREE.DirectionalLight(0xffffff, 2);
        dirLight.position.set(-2, 5, 4);
        dirLight.castShadow = true;
        scene.add(dirLight);

        const floor = new THREE.Mesh(
            new THREE.PlaneGeometry(20, 20),
            new THREE.MeshStandardMaterial({ color: 0x3a4050 }),
        );
        floor.rotation.x = -Math.PI / 2;
        floor.receiveShadow = true;
        scene.add(floor);

        const resize = () => {
            const { clientWidth: w, clientHeight: h } = container;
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

        return () => {
            renderer.setAnimationLoop(null);
            observer.disconnect();
            controls.dispose();
            renderer.dispose();
            container.removeChild(renderer.domElement);
        };
    }, []);

    useEffect(() => {
        if (!glb) return;
        let cancelled = false;
        new GLTFLoader().parse(glb, '', (gltf) => {
            if (cancelled) return;
            const material = new THREE.MeshStandardMaterial({ color: 0xd9b8a0, roughness: 0.6 });
            gltf.scene.traverse((child) => {
                if (child.isMesh) {
                    child.material = material;
                    child.geometry.computeVertexNormals();
                    child.castShadow = true;
                }
            });
            const scene = sceneRef.current;
            if (bodyRef.current) {
                scene.remove(bodyRef.current);
                bodyRef.current.traverse((child) => {
                    if (child.isMesh) {
                        child.geometry.dispose();
                        child.material.dispose();
                    }
                });
            }
            bodyRef.current = gltf.scene;
            scene.add(gltf.scene);
        }, (error) => console.error(error));
        return () => { cancelled = true; };
    }, [glb]);

    return <div ref={containerRef} className="w-full h-full" />;
};

ThreeCanvas.propTypes = {
    glb: PropTypes.instanceOf(ArrayBuffer),
};

export default ThreeCanvas;
