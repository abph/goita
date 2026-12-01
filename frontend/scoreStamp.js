const DIRECTIONS = {
  A: [0, 1],
  B: [1, 0],
  C: [0, -1],
  D: [-1, 0],
};

export function drawScoreStampBubble(context, stamp, physToSeat, x, y, width, height, tail) {
  const phys = Object.keys(DIRECTIONS).find(side => physToSeat?.[side] === stamp.seat);
  context.fillStyle = "#fff";
  context.beginPath();
  if (context.roundRect) context.roundRect(x, y, width, height, tail);
  else context.rect(x, y, width, height);
  context.fill();

  if (phys) {
    const [dx, dy] = DIRECTIONS[phys];
    const anchorX = x + width * (1 + dx) / 2;
    const anchorY = y + height * (1 + dy) / 2;
    context.beginPath();
    context.moveTo(anchorX - dy * tail, anchorY + dx * tail);
    context.lineTo(anchorX + dx * tail, anchorY + dy * tail);
    context.lineTo(anchorX + dy * tail, anchorY - dx * tail);
    context.closePath();
    context.fill();
  }

  const image = stamp.image;
  const padding = tail / 2;
  const scale = Math.min((width - 2 * padding) / image.naturalWidth,
    (height - 2 * padding) / image.naturalHeight);
  const stampWidth = image.naturalWidth * scale;
  const stampHeight = image.naturalHeight * scale;
  context.drawImage(image, x + (width - stampWidth) / 2, y + (height - stampHeight) / 2,
    stampWidth, stampHeight);
}
