import React, {useState} from 'react';
import {createRoot} from 'react-dom/client';
import {
  Background, Controls, Handle, MarkerType, Position, ReactFlow,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import './editor.css';

function Phoneme({data}) {
  return (
    <div className={'phoneme ' + (data.highlighted ? 'highlighted' : '')}>
      <Handle type="target" position={Position.Left} aria-label="Вход" />
      <span>{data.label}</span>
      <Handle type="source" position={Position.Right} aria-label="Выход" />
    </div>
  );
}

const nodeTypes = {phoneme: Phoneme};

function Editor({data, send}) {
  const [source, setSource] = useState('');
  const [target, setTarget] = useState('');
  const [dragSource, setDragSource] = useState('');
  const {labels, edges, shown, allowed, chain, colors} = data;
  const pair = allowed[source]?.[target];
  const forward = edges.some(edge => edge.source === source && edge.target === target);
  const backward = edges.some(edge => edge.target === source && edge.source === target);

  function apply(action, from = source, to = target) {
    send('edit', {action, source: from, target: to});
  }

  const nodes = Object.keys(labels).map((label, index, all) => {
    const angle = index * 2 * Math.PI / all.length;
    const highlighted = label === source || label === target
      || chain.some(edge => edge.includes(label)) || Boolean(allowed[dragSource]?.[label]);
    return {
      id: label, type: 'phoneme', ariaLabel: 'Фонема ' + label,
      position: {x: Math.cos(angle) * 620, y: Math.sin(angle) * 430},
      data: {label, highlighted},
    };
  });
  const links = shown.map(edge => {
    const {source: from, target: to, feature} = edge;
    const selected = from === source && to === target;
    const inChain = chain.some(([a, b]) => a === from && b === to);
    const incident = source && (from === source || to === source);
    const dimmed = chain.length ? !inChain && !selected : source && !incident;
    const color = colors[feature] || '#737b89';
    return {
      id: JSON.stringify([from, to]), source: from, target: to,
      type: 'default', interactionWidth: 14,
      markerEnd: {type: MarkerType.ArrowClosed, color},
      style: {stroke: color, strokeWidth: selected || inChain ? 4 : 2, opacity: dimmed ? 0.2 : 1},
      ariaLabel: from + ' → ' + to + ', ' + feature,
      zIndex: selected || inChain ? 1 : 0,
    };
  });

  return (
    <div className="graph-editor">
      <div className="graph-canvas">
        <ReactFlow
          nodes={nodes}
          edges={links}
          nodeTypes={nodeTypes}
          nodesDraggable={false}
          edgesReconnectable={false}
          deleteKeyCode={null}
          minZoom={0.15}
          fitView
          fitViewOptions={{padding: 0.12}}
          zoomOnScroll={false}
          isValidConnection={({source: from, target: to}) => Boolean(allowed[from]?.[to])}
          onConnectStart={(_, {nodeId}) => setDragSource(nodeId)}
          onConnectEnd={() => setDragSource('')}
          onConnect={({source: from, target: to}) => {
            setSource(from);
            setTarget(to);
            if (!edges.some(edge => edge.source === from && edge.target === to)) {
              apply('enable', from, to);
            }
          }}
          onNodeClick={(_, node) => { setSource(node.id); setTarget(''); }}
          onEdgeClick={(_, edge) => { setSource(edge.source); setTarget(edge.target); }}
          ariaLabelConfig={{
            'controls.ariaLabel': 'Управление масштабом',
            'controls.zoomIn.ariaLabel': 'Приблизить',
            'controls.zoomOut.ariaLabel': 'Отдалить',
            'controls.fitView.ariaLabel': 'Показать весь граф',
          }}
        >
          <Background gap={18} />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
      <aside className="graph-panel" aria-label="Редактирование перехода">
        <h3>Связь</h3>
        <p>Потяни правую точку фонемы к левой точке другой. Чтобы изменить связь, нажми на стрелку.</p>
        <div className="graph-pair">
          <label>Из<select value={source} onChange={event => setSource(event.target.value)}>
            <option value="">Фонема</option>
            {Object.keys(labels).map(label => <option key={label}>{label}</option>)}
          </select></label>
          <label>В<select value={target} onChange={event => setTarget(event.target.value)}>
            <option value="">Фонема</option>
            {Object.keys(labels).map(label => <option key={label}>{label}</option>)}
          </select></label>
        </div>
        {source && target && (pair ? <>
          <p aria-live="polite"><strong>{pair.feature}</strong> · {pair.from} → {pair.to}</p>
          <div className="graph-actions">
            <button disabled={forward} onClick={() => apply('enable')}>Добавить</button>
            <button disabled={!forward} onClick={() => apply('disable')}>Отключить</button>
            <button disabled={!forward} onClick={() => apply('reverse')}>Развернуть</button>
            <button disabled={forward && backward} onClick={() => apply('both')}>Оба направления</button>
          </div>
        </> : <p role="status">Переход должен менять один признак внутри одного типа фонем.</p>)}
        {source && <details>
          <summary>Фонема {source} · {labels[source].ipa}</summary>
          <dl>{Object.entries({...labels[source].features, ...labels[source].counts})
            .map(([key, value]) => <React.Fragment key={key}>
              <dt>{key}</dt><dd>{String(value)}</dd>
            </React.Fragment>)}</dl>
        </details>}
        <ul className="graph-legend" aria-label="Цвета признаков">
          {[...new Set(shown.map(edge => edge.feature))].sort().map(feature =>
            <li key={feature}><span style={{background: colors[feature] || '#737b89'}} />{feature}</li>
          )}
        </ul>
      </aside>
    </div>
  );
}

const roots = new WeakMap();

export default function render({parentElement, data, setTriggerValue}) {
  const container = parentElement.querySelector('.graph-editor-root');
  let root = roots.get(container);
  if (!root) {
    root = createRoot(container);
    roots.set(container, root);
  }
  root.render(<Editor key={data.base} data={data} send={setTriggerValue} />);
}
