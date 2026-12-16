const $ = (id) => document.getElementById(id);

const DEADZONE = 0.15;
const MIN_DRAG_METERS = 0.01;
// How far the stick tilts, in stick widths.
const STICK_TRAVEL = 0.4;
const POLL_MS = 400;
const CONTROL_HZ = 50;
const STATUS = {
  running: ['Running', ''],
  success: ['Success', 'success'],
  fell: ['Fell', 'failed'],
  time_limit: ['Time up', 'failed'],
  ended: ['Ended', 'failed'],
};

let state = null;
let stepMeters = 0.02;
let busy = false;

function formatTime(seconds) {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}

function setBusy(value) {
  busy = value;
  document.querySelectorAll('button, select').forEach((element) => { element.disabled = value; });
  document.querySelectorAll('.stick').forEach((stick) => stick.classList.toggle('locked', value));
}

function showAction(text, kind = '') {
  $('lastAction').textContent = text;
  $('lastAction').className = kind;
}

async function send(type, fields = {}, button = null) {
  if (busy) return;
  const loading = type === 'reset' || type === 'set_task';
  if (loading) setBusy(true);
  button?.classList.add('latched');
  try {
    const response = await fetch('/api/command', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ type, ...fields }),
    });
    const reply = await response.json();
    if (response.ok) applyState(reply);
    else showAction(`Refused: ${reply.error}`, 'error');
  } catch (error) {
    showAction(`Failed: ${error.message}`, 'error');
  } finally {
    button?.classList.remove('latched');
    if (loading) setBusy(false);
  }
}

function applyState(next) {
  const previous = state;
  state = next;

  if (!previous) $('taskSelect').replaceChildren(...next.tasks.map((task) => new Option(task.replaceAll('_', ' '), task)));
  $('taskSelect').value = next.task;
  $('seed').textContent = `Seed ${next.seed}`;
  if (previous?.command_count !== next.command_count) {
    showAction(next.last_command, next.last_command.endsWith('limit') ? 'limit' : '');
  }
  $('clock').textContent = `${formatTime(next.step / CONTROL_HZ)} / ${formatTime(next.step_limit / CONTROL_HZ)}`;

  const [label, outcome] = STATUS[next.status];
  $('status').textContent = next.paused ? 'Paused' : label;
  $('status').className = outcome;
  $('screen').className = `screen ${outcome}`;
  if (outcome) $('outcome').textContent = label;
  $('pauseKey').querySelector('use').setAttribute('href', next.paused ? '#play' : '#pause');
  $('pauseKey').querySelector('span').textContent = next.paused ? 'Resume' : 'Pause';
  $('orientationKey').classList.toggle('on', next.orientation_locked);

  const onboard = next.view === 'onboard';
  $('viewKey').classList.toggle('hidden', !next.allow_outside_view);
  $('viewKey').classList.toggle('on', !onboard);
  $('views').classList.toggle('onboard', onboard);
  document.querySelectorAll('[data-view]').forEach((button) => button.classList.toggle('on', button.dataset.view === next.view));

  const [lowest, highest] = next.height_range;
  const atTop = next.height >= highest;
  const atBottom = next.height <= lowest;
  $('height').textContent = `${next.height.toFixed(2)} m${atTop ? ' max' : atBottom ? ' min' : ''}`;
  $('gauge').classList.toggle('limit', atTop || atBottom);
  $('gauge').firstElementChild.style.width = `${100 * (next.height - lowest) / (highest - lowest)}%`;
  $('standKey').classList.toggle('spent', atTop);
  $('crouchKey').classList.toggle('spent', atBottom);
  document.querySelectorAll('.lean').forEach((button) => button.classList.toggle('hidden', next.pitch === null));

  for (const [side, arm] of Object.entries(next.arms)) {
    const panel = $(side);
    const tracking = arm.blocked ? 'At limit' : 'Tracking';
    const readout = panel.querySelector('.readout');
    // Positions are privileged: the onboard view shows only what the robot sees.
    if (!panel.querySelector('.held')) {
      readout.textContent = onboard ? tracking : arm.position.map((value) => value.toFixed(2)).join('  ');
    }
    readout.classList.toggle('alert', arm.blocked);
    panel.querySelector('.open').classList.toggle('on', !arm.closed);
    panel.querySelector('.grab').classList.toggle('on', arm.closed);
  }

  $('recordKey').classList.toggle('on', next.recording !== null);
  $('recordKey').textContent = next.recording === null ? 'Rec' : `Stop ${formatTime(next.recorded_seconds)}`;
  $('savedKey').querySelector('span').textContent = `Saved ${next.recordings.length}`;
  if (next.recording_error && previous?.recording_error !== next.recording_error) {
    showAction(`Recording failed: ${next.recording_error}`, 'error');
  }
  if (JSON.stringify(previous?.recordings) !== JSON.stringify(next.recordings)) renderRecordings(next.recordings);
}

function renderRecordings(recordings) {
  const rows = recordings.map((recording) => {
    const name = document.createElement('span');
    name.textContent = name.title = recording.name;
    const size = document.createElement('span');
    size.className = 'size';
    size.textContent = `${recording.megabytes.toFixed(1)} MB`;
    const download = document.createElement('a');
    download.href = `/recordings/${recording.name}`;
    download.download = recording.name;
    download.textContent = 'Download';
    const remove = document.createElement('button');
    remove.textContent = 'Delete';
    remove.ariaLabel = `Delete ${recording.name}`;
    remove.addEventListener('click', () => send('delete_recording', { name: recording.name }));
    const row = document.createElement('div');
    row.className = 'recording';
    row.append(name, size, download, remove);
    return row;
  });
  if (rows.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'empty';
    empty.textContent = 'No videos yet. Press Rec to make one.';
    rows.push(empty);
  }
  $('drawer').replaceChildren(...rows);
}

function setupStick(side, panel) {
  const pad = panel.querySelector('.pad');
  const stick = panel.querySelector('.stick');
  const readout = panel.querySelector('.readout');
  let drag = null;

  // Up on the screen is forward, left on the screen is the robot's left.
  function offset() {
    const tilt = Math.hypot(drag.x, drag.y);
    const meters = Math.max(tilt * stepMeters, MIN_DRAG_METERS);
    return { forward: -drag.y / tilt * meters, left: -drag.x / tilt * meters };
  }

  function describe({ forward, left }) {
    const ahead = `${forward < 0 ? 'back' : 'fwd'} ${Math.abs(forward * 100).toFixed(1)}`;
    return `${ahead}, ${left < 0 ? 'right' : 'left'} ${Math.abs(left * 100).toFixed(1)} cm`;
  }

  function release(commit) {
    if (!drag) return;
    const move = commit && Math.hypot(drag.x, drag.y) >= DEADZONE ? offset() : null;
    drag = null;
    stick.classList.remove('held');
    stick.removeAttribute('style');
    if (move) send('move_arm', { side, ...move });
  }

  stick.addEventListener('pointerdown', (event) => {
    if (busy || event.button !== 0) return;
    event.preventDefault();
    stick.setPointerCapture(event.pointerId);
    const box = pad.getBoundingClientRect();
    drag = {
      centerX: box.left + box.width / 2,
      centerY: box.top + box.height / 2,
      radius: stick.offsetWidth * STICK_TRAVEL,
      x: 0,
      y: 0,
    };
    stick.classList.add('held');
  });
  stick.addEventListener('pointermove', (event) => {
    if (!drag) return;
    const dx = event.clientX - drag.centerX;
    const dy = event.clientY - drag.centerY;
    const scale = Math.max(Math.hypot(dx, dy), drag.radius);
    drag.x = dx / scale;
    drag.y = dy / scale;
    stick.style.transform = `translate(${drag.x * drag.radius}px, ${drag.y * drag.radius}px)`;
    const tilt = Math.hypot(drag.x, drag.y);
    readout.textContent = tilt < DEADZONE ? '' : describe(offset());
  });
  stick.addEventListener('pointerup', () => release(true));
  stick.addEventListener('pointercancel', () => release(false));
}

for (const [side, name] of [['left', 'Left arm'], ['right', 'Right arm']]) {
  const panel = $('armTemplate').content.firstElementChild.cloneNode(true);
  panel.id = side;
  panel.querySelector('.name').textContent = name;
  panel.querySelectorAll('[aria-label]').forEach((element) => {
    element.ariaLabel = `${side === 'left' ? 'Left' : 'Right'} ${element.ariaLabel}`;
  });
  panel.querySelectorAll('[data-command]').forEach((button) => {
    button.dataset.side = side;
  });
  document.body.append(panel);
  setupStick(side, panel);
}

// A button's data attributes are its command and the command's fields.
document.addEventListener('click', (event) => {
  const button = event.target.closest('[data-command]');
  if (!button) return;
  const { command, ...data } = button.dataset;
  const fields = Object.fromEntries(Object.entries(data).map(([key, value]) => {
    if (['forward', 'left', 'up'].includes(key)) return [key, Number(value) * stepMeters];
    if (['degrees', 'delta'].includes(key)) return [key, Number(value)];
    return [key, key === 'closed' ? value === 'true' : value];
  }));
  send(command, fields, button);
});

document.querySelectorAll('[data-step]').forEach((button) => button.addEventListener('click', () => {
  stepMeters = Number(button.dataset.step);
  document.querySelectorAll('[data-step]').forEach((other) => other.classList.toggle('on', other === button));
}));
$('taskSelect').addEventListener('change', (event) => send('set_task', { task: event.target.value }));
$('nextSeed').addEventListener('click', () => send('reset', { seed: state.seed + 1 }));
$('viewKey').addEventListener('click', () => send('set_view', { view: state.view === 'onboard' ? 'rec_third' : 'onboard' }));
$('pauseKey').addEventListener('click', () => send('set_paused', { paused: !state.paused }));
$('orientationKey').addEventListener('click', () => send('lock_orientation', { locked: !state.orientation_locked }));
$('recordKey').addEventListener('click', () => send(state.recording ? 'stop_recording' : 'start_recording'));
$('savedKey').addEventListener('click', () => $('drawer').classList.toggle('hidden'));

async function poll() {
  if (!busy && !document.hidden) {
    try {
      const reply = await (await fetch('/api/state')).json();
      if (!busy) applyState(reply);
    } catch {
      $('status').textContent = 'Offline';
      $('status').className = 'failed';
    }
  }
  setTimeout(poll, POLL_MS);
}
poll();
