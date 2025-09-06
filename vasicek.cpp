#include<iostream>
#include<vector>
#include<random>
#include<cmath>
#include<Eigen/Dense>
#include "csv.h"

class TimeSeriesModels {
    
    protected :

    std::normal_distribution<> noise;
    std::mt19937 gen;

    public :

    TimeSeriesModels(){
        this->gen.seed(std::random_device{}());
        this->noise = std::normal_distribution<>(0.0, 1.0);
    }

    double get_standard_noise(){
        return this->noise(gen) ;
    }

    virtual double simulate_next_value(double current_value){
        return 0;
    }

    virtual void fit(const std::vector<double>& r){}

    virtual void show_params(){}
};

class RandomWalk : public TimeSeriesModels {

    private :

    double sigma;
    
    public :

    double simulate_next_value(double current_value){
        double noise = this->get_standard_noise() * this->sigma ;
        return current_value + noise;
    }

    void fit(const std::vector<double>& r){
        int n = r.size();
        double sum = 0;
        for(int i = 1; i < n; i++){
            sum += std::pow((r[i] - r[i-1]),2);
        }
        this->sigma = std::sqrt(sum / (n-1));
    }

    void show_params(){
        std::cout<<"Sigma : "<<this->sigma<<std::endl;
    }
};


class AR1 : public TimeSeriesModels {
    private : 
    
    double alpha ; 
    double beta;
    double sigma ;

    public :

    double simulate_next_value(double current_value){
        double noise = this->get_standard_noise() * this->sigma ;
        return (this->alpha) + (this->beta)*current_value + noise ;
    }

    void fit(const std::vector<double>& r) {
        int n = r.size();
        Eigen::VectorXd y(n-1);
        Eigen::MatrixXd X(n-1, 2);

        // Fill regression design
        for (int i = 1; i < n; i++) {
            y(i-1) = r[i];          // dependent variable
            X(i-1,0) = 1.0;         // intercept
            X(i-1,1) = r[i-1];      // lagged value
        }

        // OLS estimate: (X^T X)^{-1} X^T y
        Eigen::VectorXd theta = (X.transpose() * X).ldlt().solve(X.transpose() * y);
        double alpha = theta(0);
        double beta  = theta(1);

        // Residual variance
        Eigen::VectorXd residuals = y - X * theta;
        double sigma = std::sqrt((residuals.array().square().sum()) / (n-2));

        this->alpha = alpha ;
        this->beta = beta;
        this->sigma = sigma;
    }

    void show_params(){
        std::cout<<"Alpha : "<<this->alpha<<std::endl;
        std::cout<<"Beta : "<<this->beta<<std::endl;
        std::cout<<"Sigma : "<<this->sigma<<std::endl;
    }
};



std::vector<double> simulate_path(double initial_value , TimeSeriesModels* model, int steps){
    std::vector<double> path(steps);
    path[0] = initial_value;
    for(int i = 1; i < steps; i++){
        path[i] = model->simulate_next_value(path[i-1]);
       
    }
    return path;
}


std::vector<std::vector<double>> generic_monte_carlo(double initial_value , TimeSeriesModels* model, int simulations, int steps){
    std::vector<std::vector<double>> paths(simulations);
    for(int i = 0; i < simulations;i++){
        paths[i] = simulate_path(initial_value, model, steps);
    }
    return paths;
}

// prices a zero coupon bond with face value 1
double price_zero_coupon_bond(TimeSeriesModels* model, int maturity){
    std::vector<std::vector<double>> paths = generic_monte_carlo(0.04 , model, 100000, 252*maturity);
    double dt = 1.0/252 ;
    double price_sum = 0;
    for(int i = 0; i < paths.size(); i++){
        std::vector<double> path = paths[i];
        double sum = 0;
        for(int j = 0; j < path.size(); j++){
            sum += path[j] * dt;
        }
        double sample_price = std::exp(-1 * sum);
        price_sum += sample_price;
    }
    return price_sum / paths.size();
}

int main(){
    io::CSVReader<3> in("sofr.csv");
    in.read_header(io::ignore_extra_column, "Effective Date", "Rate Type", "Rate (%)");
    std::vector<double> data;
    std::string date; std::string type; double rate;
    while(in.read_row(date, type, rate)){
        data.push_back(rate/100);
    }
    std::reverse(data.begin(), data.end());

    TimeSeriesModels* ar1 = new AR1();

    std::cout<<"AR 1 Params : "<<std::endl;
    ar1->fit(data);
    ar1->show_params();

    std::cout<<"RW Params : "<<std::endl;
    TimeSeriesModels* rw = new RandomWalk();
    rw->fit(data);
    rw->show_params();

    std::cout<<"AR 1 Price : "<<std::endl;
    double price = price_zero_coupon_bond(ar1,5);
    std::cout<<price<<std::endl;

    std::cout<<"RW Price : "<<std::endl;
    double price_rw = price_zero_coupon_bond(rw,5);
    std::cout<<price_rw<<std::endl;
}