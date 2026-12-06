#[derive(Default, Clone, Debug)]
pub struct Statistic {
    pub ch1: u16,
    pub ch2: u16,
    pub ch3: u16,
    pub ch4: u16,
}

impl Statistic {
    pub fn new(ch1: u16, ch2: u16, ch3: u16, ch4: u16) -> Self {
        Statistic { ch1, ch2, ch3, ch4 }
    }
}

#[derive(Default, Clone, Debug)]
pub struct Dispersion {
    pub ch1: f32,
    pub ch2: f32,
    pub ch3: f32,
    pub ch4: f32,
}

impl Dispersion {
    pub fn new(ch1: f32, ch2: f32, ch3: f32, ch4: f32) -> Self {
        Dispersion { ch1, ch2, ch3, ch4 }
    }
}

impl TryFrom<Vec<f32>> for Dispersion {
    type Error = super::error::ProcessingError;

    fn try_from(value: Vec<f32>) -> Result<Self, Self::Error> {
        if value.len() != 4 {
            return Err(Self::Error::InvalidDispersion);
        }

        Ok(Dispersion::new(value[0], value[1], value[2], value[3]))
    }
}
