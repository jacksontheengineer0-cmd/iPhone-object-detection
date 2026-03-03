let objectModel, poseModel;

async function main() {
    // Load both models in parallel for speed
    [objectModel, poseModel] = await Promise.all([
        cocoSsd.load(),
        posenet.load({
            architecture: 'MobileNetV1',
            outputStride: 16,
            multiplier: 0.75
        })
    ]);

    document.getElementById('loader').style.display = 'none';
    await setupCamera();
    video.play();
    detectFrame();
}

async function detectFrame() {
    // Run both detections
    const [objects, pose] = await Promise.all([
        objectModel.detect(video),
        poseModel.estimateSinglePose(video, { flipHorizontal: false })
    ]);

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // 1. Draw Bounding Boxes for all objects
    objects.forEach(obj => {
        ctx.strokeStyle = "#00FF00"; // Green for objects
        ctx.lineWidth = 2;
        ctx.strokeRect(...obj.bbox);
        ctx.fillStyle = "#00FF00";
        ctx.fillText(`${obj.class}`, obj.bbox[0], obj.bbox[1] > 10 ? obj.bbox[1] - 5 : 10);
    });

    // 2. Draw Skeleton if a person is found
    if (pose.score > 0.1) {
        drawSkeleton(pose);
    }

    requestAnimationFrame(detectFrame);
}

function drawSkeleton(pose) {
    // Draw joints
    pose.keypoints.forEach(kp => {
        if (kp.score > 0.5) {
            ctx.fillStyle = "#FF3B30"; // iOS Red for joints
            ctx.beginPath();
            ctx.arc(kp.position.x, kp.position.y, 4, 0, 2 * Math.PI);
            ctx.fill();
        }
    });

    // Draw connecting lines
    const connections = posenet.getAdjacentKeyPoints(pose.keypoints, 0.5);
    connections.forEach(points => {
        ctx.beginPath();
        ctx.moveTo(points[0].position.x, points[0].position.y);
        ctx.lineTo(points[1].position.x, points[1].position.y);
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 2;
        ctx.stroke();
    });
}