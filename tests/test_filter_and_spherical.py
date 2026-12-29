# Regression tests for the instrument response weighting and the
# la0/lo0 offsets of the spherical harmonics model.
# Run with "python tests/test_filter_and_spherical.py" or with pytest.
import os
import tempfile

import numpy as np
import spiderman as sp

h = 6.62607004e-34
c = 299792458.0
kb = 1.38064852e-23


def base_params(model, **kwargs):
	p = sp.ModelParams(brightness_model=model, **kwargs)
	p.n_layers = 20
	p.t0 = 0.0
	p.per = 1.0
	p.a_abs = 0.02
	p.inc = 90.0
	p.ecc = 0.0
	p.w = 90.0
	p.rp = 0.1
	p.a = 5.0
	p.p_u1 = 0.0
	p.p_u2 = 0.0
	p.eclipse = False
	return p


def peak_offset(p):
	# phase of the maximum of the first harmonic of the phase curve,
	# in degrees relative to secondary eclipse (negative = before eclipse)
	t = np.linspace(0, 1, 400, endpoint=False)
	lc = np.asarray(sp.lightcurve(t, p))
	ph = 2*np.pi*(t - 0.5)
	return np.degrees(np.arctan2(np.sum(lc*np.sin(ph)), np.sum(lc*np.cos(ph))))


def spherical_offset(la0, lo0):
	p = base_params('spherical')
	p.degree = 2
	p.la0 = la0
	p.lo0 = lo0
	p.sph = [3e-3, 0.0, 0.0, 1e-3]
	return peak_offset(p)


def test_spherical_lo0_moves_peak_in_degrees():
	# a longitude offset of the co-ordinate centre must move the phase curve
	# peak by the same angle, with the sign convention of the hotspot model
	p = base_params('hotspot_b')
	p.la0 = 0.0
	p.lo0 = 30.0
	p.p_b = 1e-4
	p.spot_b = 3e-3
	p.size = 40
	hot = peak_offset(p)
	assert abs(hot + 30.0) < 0.5
	for lo0 in [10.0, 30.0, -45.0]:
		off = spherical_offset(0.0, lo0)
		assert abs(off + lo0) < 0.5, (lo0, off)
	assert abs(spherical_offset(0.0, 30.0) - hot) < 0.5


def test_spherical_la0_does_not_move_peak_in_longitude():
	# for an edge-on orbit, tilting the map in latitude must not shift the
	# phase of the peak
	for la0 in [10.0, 30.0]:
		off = spherical_offset(la0, 0.0)
		assert abs(off) < 0.5, (la0, off)


def photon_ratio(Tp, Ts, l1, l2):
	wvl = np.linspace(l1, l2, 20001)
	bp = 1.0/(np.exp(h*c/(wvl*kb*Tp)) - 1.0)/wvl**5
	bs = 1.0/(np.exp(h*c/(wvl*kb*Ts)) - 1.0)/wvl**5
	return np.trapz(bp*wvl, wvl)/np.trapz(bs*wvl, wvl)


def test_flat_response_gives_photon_weighting():
	# a flat response in counts per photon must give the photon-weighted
	# (integral of F_lambda * lambda) planet to star flux ratio
	l1, l2 = 0.6e-6, 1.0e-6
	Tp, Ts = 1500.0, 4500.0

	fd, fname = tempfile.mkstemp(suffix='.txt')
	with os.fdopen(fd, 'w') as f:
		for wvl in np.linspace(0.5e-6, 1.1e-6, 61):
			f.write('{} {}\n'.format(wvl, 1.0))
	try:
		p = base_params('uniform temperature')
		p.n_layers = 5
		p.T_p = Tp
		p.T_s = Ts
		p.l1 = l1
		p.l2 = l2
		p.filter = fname
		lc = np.asarray(sp.lightcurve(np.array([0.5]), p))
	finally:
		os.remove(fname)

	depth = lc[0] - 1.0
	expected = p.rp**2*photon_ratio(Tp, Ts, l1, l2)
	assert abs(depth/expected - 1.0) < 0.01, (depth, expected)


if __name__ == '__main__':
	test_spherical_lo0_moves_peak_in_degrees()
	test_spherical_la0_does_not_move_peak_in_longitude()
	test_flat_response_gives_photon_weighting()
	print('all tests passed')
