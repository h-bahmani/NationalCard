// import http from 'k6/http';
// import { check } from 'k6';

// const image = open(
//   'C:/Users/ext.h.bahmanighajar/Downloads/AX/AX/8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg',
//   'b'
// );

// const VUS = Number(__ENV.VUS || 10);

// export const options = {
//   vus: VUS,
//   iterations: VUS,
// };

// export default function () {
//   const res = http.post(
//     'http://127.0.0.1:8510/v1/extract',
//     {
//       file: http.file(image, 'test_card.jpg', 'image/jpeg'),
//     },
//     {
//       timeout: '30s',
//     }
//   );

//   check(res, {
//     'HTTP 200': (r) => r.status === 200,
//     'no 5xx': (r) => r.status < 500,
//   });

//   console.log(
//     `status=${res.status} duration=${Math.round(res.timings.duration)}ms`
//   );
// }

import http from 'k6/http';
import { check, sleep } from 'k6';

const image = open(
  'C:/Users/ext.h.bahmanighajar/Downloads/AX/AX/8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg',
  'b'
);

const VUS = Number(__ENV.VUS || 10);
const DURATION = __ENV.DURATION || '60s';

export const options = {
  scenarios: {
    company_clients: {
      executor: 'constant-vus',
      vus: VUS,
      duration: DURATION,
    },
  },

  thresholds: {
    http_req_failed: ['rate<0.20'],
    http_req_duration: ['p(95)<30000'],
  },
};

export default function () {
  const payload = {
    file: http.file(
      image,
      'card.jpg',
      'image/jpeg'
    ),
  };

  const start = Date.now();

  const res = http.post(
    'http://127.0.0.1:8510/v1/extract',
    payload,
    {
      timeout: '30s',
    }
  );

  const elapsed = Date.now() - start;

  check(res, {
    'HTTP 200': (r) => r.status === 200,
    'no HTTP 500': (r) => r.status !== 500,
    'no HTTP 502': (r) => r.status !== 502,
    'no HTTP 503': (r) => r.status !== 503,
  });

  if (res.status === 200) {
    console.log(
      `OK status=200 duration=${elapsed}ms`
    );
  } else if (res.status === 0) {
    console.log(
      `TIMEOUT duration=${elapsed}ms`
    );
  } else {
    console.log(
      `status=${res.status} duration=${elapsed}ms`
    );
  }

  sleep(1);
}